import os
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.abstract_recommender import GeneralRecommender


class SAGF(GeneralRecommender):
    """Semantic Anchor-Guided Fusion with Multi-Grained Contrastive Enhancement.
    """

    def __init__(self, config, dataset):
        super(SAGF, self).__init__(config, dataset)
        self.embedding_dim = config['embedding_size']
        self.feat_embed_dim = config['feat_embed_dim']
        self.knn_k = config['knn_k']
        self.cf_model = config['cf_model']
        self.n_layers = config['n_mm_layers']
        self.n_ui_layers = config['n_ui_layers']
        self.build_item_graph = True
        self.mm_image_weight = config['mm_image_weight']
        self.dropout = config['dropout']
        self.cur_epoch = 0

        self.alpha = float(config['alpha'])
        self.residual_ratio = float(config['residual_ratio'])  # mu_0

        self.lambda_alignment = config['lambda_alignment']  # lambda_FCC
        if self.alpha <= 0:
            raise ValueError('alpha must be positive')
        if not 0.0 <= self.residual_ratio <= 1.0:
            raise ValueError('residual_ratio (mu_0) must be in [0, 1]')

        self.theta = nn.Parameter(torch.empty(3, self.embedding_dim))
        nn.init.xavier_normal_(self.theta)

        # The fixed-fusion mode implements the validation-tuned w/o SAF ablation.
        try:
            self.fusion_mode = config['fusion_mode'] or 'saf'
        except KeyError:
            self.fusion_mode = 'saf'
        if self.fusion_mode not in ('saf', 'fixed'):
            raise ValueError("fusion_mode must be 'saf' or 'fixed'")
        self.fixed_text_weight = None
        if self.fusion_mode == 'fixed':
            self.fixed_text_weight = float(config['fixed_text_weight'])
            if not 0.0 <= self.fixed_text_weight <= 1.0:
                raise ValueError('fixed_text_weight must be in [0, 1]')

        self.contrastive_temp = config['contrastive_temp']
        self.lambda_contrastive = config['lambda_contrastive']
        self.lambda_orthogonal = config['lambda_orthogonal']  # lambda_SDR

        self.n_nodes = self.n_users + self.n_items


        v_feat_dim, t_feat_dim = 0, 0
        if self.v_feat is not None:
            self.image_embedding = nn.Embedding.from_pretrained(self.v_feat, freeze=False)
            v_feat_dim = self.v_feat.shape[1]

            self.v_preference = nn.Parameter(nn.init.xavier_normal_(torch.tensor(
                np.random.randn(self.n_users, self.embedding_dim), dtype=torch.float32, requires_grad=True), gain=1).to(
                self.device))
            self.v_MLP = nn.Linear(v_feat_dim, 4 * self.embedding_dim)
            self.v_MLP_1 = nn.Linear(4 * self.embedding_dim, self.embedding_dim, bias=False)

        if self.t_feat is not None:
            self.text_embedding = nn.Embedding.from_pretrained(self.t_feat, freeze=False)
            t_feat_dim = self.t_feat.shape[1]
            self.t_preference = nn.Parameter(nn.init.xavier_normal_(torch.tensor(
                np.random.randn(self.n_users, self.embedding_dim), dtype=torch.float32, requires_grad=True), gain=1).to(
                self.device))
            self.t_MLP = nn.Linear(t_feat_dim, 4 * self.embedding_dim)
            self.t_MLP_1 = nn.Linear(4 * self.embedding_dim, self.embedding_dim, bias=False)

        self.id_preference = nn.Parameter(nn.init.xavier_normal_(torch.tensor(
            np.random.randn(self.n_users, self.embedding_dim), dtype=torch.float32, requires_grad=True), gain=1).to(
            self.device))


        self.visual_projector = nn.Sequential(
            nn.Linear(self.embedding_dim, self.embedding_dim // 2),
            nn.ReLU(),
            nn.Linear(self.embedding_dim // 2, self.embedding_dim // 4)
        )

        self.text_projector = nn.Sequential(
            nn.Linear(self.embedding_dim, self.embedding_dim // 2),
            nn.ReLU(),
            nn.Linear(self.embedding_dim // 2, self.embedding_dim // 4)
        )

        # Keep this legacy module name so existing checkpoints still load.
        self.structure_projector = nn.Sequential(
            nn.Linear(self.embedding_dim, self.embedding_dim // 2),
            nn.ReLU(),
            nn.Linear(self.embedding_dim // 2, self.embedding_dim // 4)
        )

        if os.path.exists(mm_adj_file):
            self.mm_adj = torch.load(mm_adj_file, map_location=self.device)
        else:
            if self.v_feat is not None:
                indices, image_adj = self.get_knn_adj_mat(self.image_embedding.weight.detach())
                self.mm_adj = image_adj
            if self.t_feat is not None:
                indices, text_adj = self.get_knn_adj_mat(self.text_embedding.weight.detach())
                self.mm_adj = text_adj
            if self.v_feat is not None and self.t_feat is not None:
                self.mm_adj = self.mm_image_weight * image_adj + (1.0 - self.mm_image_weight) * text_adj
                del text_adj
                del image_adj
            torch.save(self.mm_adj, mm_adj_file)

        # A full evaluation computes item representations once and reuses them for user batches.
        self._eval_embeddings = None

    def cross_modal_contrastive_loss(self, visual_emb, text_emb, joint_emb):
        visual_proj = F.normalize(self.visual_projector(visual_emb), dim=-1)
        text_proj = F.normalize(self.text_projector(text_emb), dim=-1)
        joint_proj = F.normalize(self.structure_projector(joint_emb), dim=-1)

        batch_size = visual_proj.size(0)

        # Contrast each pair using the same item's position as the positive.
        contrastive_losses = []

        # Visual-text pair.
        visual_text_scores = torch.matmul(visual_proj, text_proj.t()) / self.contrastive_temp
        item_labels = torch.arange(batch_size).to(self.device)
        contrastive_losses.append(F.cross_entropy(visual_text_scores, item_labels))

        # Visual-joint pair.
        visual_joint_scores = torch.matmul(visual_proj, joint_proj.t()) / self.contrastive_temp
        contrastive_losses.append(F.cross_entropy(visual_joint_scores, item_labels))

        # Text-joint pair.
        text_joint_scores = torch.matmul(text_proj, joint_proj.t()) / self.contrastive_temp
        contrastive_losses.append(F.cross_entropy(text_joint_scores, item_labels))

        return sum(contrastive_losses) / len(contrastive_losses)

    def semantic_diversity_regularization(self, visual_emb, text_emb, joint_emb):
        if visual_emb.size(0) < 2:
            return visual_emb.new_zeros(())

        covariance_penalties = []

        modalities = [visual_emb, text_emb, joint_emb]
        for i in range(len(modalities)):
            for j in range(i + 1, len(modalities)):
                # Center each modality over items before computing covariance.
                modal1_centered = modalities[i] - torch.mean(modalities[i], dim=0, keepdim=True)
                modal2_centered = modalities[j] - torch.mean(modalities[j], dim=0, keepdim=True)

                # Covariance between this modality pair.
                cov_matrix = torch.matmul(modal1_centered.t(), modal2_centered) / (modal1_centered.size(0) - 1)

                # Squared Frobenius norm of the covariance matrix.
                covariance_penalties.append(torch.sum(cov_matrix ** 2))

        return (sum(covariance_penalties) / len(covariance_penalties)
                if covariance_penalties else 0)

    def get_knn_adj_mat(self, mm_embeddings):
        context_norm = mm_embeddings.div(torch.norm(mm_embeddings, p=2, dim=-1, keepdim=True))
        sim = torch.mm(context_norm, context_norm.transpose(1, 0))
        _, knn_ind = torch.topk(sim, self.knn_k, dim=-1)
        adj_size = sim.size()
        del sim
        # Construct the sparse adjacency matrix.
        indices0 = torch.arange(knn_ind.shape[0]).to(self.device)
        indices0 = torch.unsqueeze(indices0, 1)
        indices0 = indices0.expand(-1, self.knn_k)
        indices = torch.stack((torch.flatten(indices0), torch.flatten(knn_ind)), 0)
        return indices, self.compute_normalized_laplacian(indices, adj_size)

    def compute_normalized_laplacian(self, indices, adj_size):
        adj = torch.sparse.FloatTensor(indices, torch.ones_like(indices[0]), adj_size)
        row_sum = 1e-7 + torch.sparse.sum(adj, -1).to_dense()
        r_inv_sqrt = torch.pow(row_sum, -0.5)
        rows_inv_sqrt = r_inv_sqrt[indices[0]]
        cols_inv_sqrt = r_inv_sqrt[indices[1]]
        values = rows_inv_sqrt * cols_inv_sqrt
        return torch.sparse.FloatTensor(indices, values, adj_size)

    def get_norm_adj_mat(self):
        A = sp.dok_matrix((self.n_users + self.n_items,
                           self.n_users + self.n_items), dtype=np.float32)
        inter_M = self.interaction_matrix
        inter_M_t = self.interaction_matrix.transpose()
        data_dict = dict(zip(zip(inter_M.row, inter_M.col + self.n_users),
                             [1] * inter_M.nnz))
        data_dict.update(dict(zip(zip(inter_M_t.row + self.n_users, inter_M_t.col),
                                  [1] * inter_M_t.nnz)))
        A._update(data_dict)
        # Symmetric degree normalization.
        sumArr = (A > 0).sum(axis=1)
        # Avoid division by zero for isolated nodes.
        diag = np.array(sumArr.flatten())[0] + 1e-7
        diag = np.power(diag, -0.5)
        D = sp.diags(diag)
        L = D * A * D
        # Convert the normalized graph to a sparse tensor.
        L = sp.coo_matrix(L)
        row = L.row
        col = L.col
        i = torch.LongTensor(np.array([row, col]))
        data = torch.FloatTensor(L.data)

        return torch.sparse.FloatTensor(i, data, torch.Size((self.n_nodes, self.n_nodes)))

    def pre_epoch_processing(self):
        """Prepare the interaction graph with optional edge dropout."""
        self.cur_epoch += 1

        if self.dropout <= .0:
            self.masked_adj = self.norm_adj
            return
        # Degree-sensitive edge pruning.
        degree_len = int(self.edge_values.size(0) * (1. - self.dropout))
        degree_idx = torch.multinomial(self.edge_values, degree_len)
        # Sample retained edges.
        keep_indices = self.edge_indices[:, degree_idx]
        # Normalize retained edges.
        keep_values = self._normalize_adj_m(keep_indices, torch.Size((self.n_users, self.n_items)))
        all_values = torch.cat((keep_values, keep_values))
        # Shift item indices into the combined user-item node space.
        keep_indices[1] += self.n_users
        all_indices = torch.cat((keep_indices, torch.flip(keep_indices, [0])), 1)
        self.masked_adj = torch.sparse.FloatTensor(all_indices, all_values, self.norm_adj.shape).to(self.device)

    def _normalize_adj_m(self, indices, adj_size):
        adj = torch.sparse.FloatTensor(indices, torch.ones_like(indices[0]), adj_size)
        row_sum = 1e-7 + torch.sparse.sum(adj, -1).to_dense()
        col_sum = 1e-7 + torch.sparse.sum(adj.t(), -1).to_dense()
        r_inv_sqrt = torch.pow(row_sum, -0.5)
        rows_inv_sqrt = r_inv_sqrt[indices[0]]
        c_inv_sqrt = torch.pow(col_sum, -0.5)
        cols_inv_sqrt = c_inv_sqrt[indices[1]]
        values = rows_inv_sqrt * cols_inv_sqrt
        return values

    def get_edge_info(self):
        """Return interaction edges and their normalized sampling weights."""
        rows = torch.from_numpy(self.interaction_matrix.row)
        cols = torch.from_numpy(self.interaction_matrix.col)
        edges = torch.stack([rows, cols]).type(torch.LongTensor)
        # Normalize edge weights for dropout sampling.
        values = self._normalize_adj_m(edges, torch.Size((self.n_users, self.n_items)))
        return edges, values

    def fixed_weight_fusion(self, text_features, visual_features, text_weight):
        text_unit = F.normalize(text_features, p=2, dim=1)
        visual_unit = F.normalize(visual_features, p=2, dim=1)
        weighted_sum = text_weight * text_unit + (1.0 - text_weight) * visual_unit
        return F.normalize(weighted_sum, p=2, dim=1)

    def semantic_anchor_guided_fusion(self, text_features, visual_features, shared_sample=None):
        eps = 1e-6
        batch_size = text_features.size(0)
        if shared_sample is None:
            shared_sample = not self.training

        text_unit = F.normalize(text_features, p=2, dim=1)
        visual_unit = F.normalize(visual_features, p=2, dim=1)

        dot_product = torch.sum(text_unit * visual_unit, dim=1, keepdim=True)
        residual_direction = visual_unit - dot_product * text_unit

        residual_norm = torch.norm(residual_direction, p=2, dim=1, keepdim=True)
        residual_unit = residual_direction / (residual_norm + eps)

        semantic_angle = torch.acos(torch.clamp(dot_product, -1 + eps, 1 - eps))

        # Training samples per item; evaluation shares one draw across all items.
        sample_count = 1 if shared_sample else batch_size
        interpolation_fraction = torch.distributions.beta.Beta(
            self.alpha, self.alpha).sample((sample_count,)).to(self.device).unsqueeze(1)

        adjusted_angle = interpolation_fraction * semantic_angle
        cos_adjusted_angle = torch.cos(adjusted_angle)
        sin_adjusted_angle = torch.sin(adjusted_angle)

        has_residual = (residual_norm.squeeze(1) >= eps)
        adjusted_features = torch.where(
            has_residual.unsqueeze(1),
            cos_adjusted_angle * text_unit + sin_adjusted_angle * residual_unit,
            text_unit
        )

        anchored_features = ((1 - self.residual_ratio) * adjusted_features
                             + self.residual_ratio * text_unit)

        return F.normalize(anchored_features, p=2, dim=1)


    def forward(self, adj, shared_sample=None):
        visual_features = self.v_MLP_1(F.leaky_relu(self.v_MLP(self.v_feat)))
        text_features = self.t_MLP_1(F.leaky_relu(self.t_MLP(self.t_feat)))

        if self.fusion_mode == 'fixed':
            joint_features = self.fixed_weight_fusion(
                text_features, visual_features, self.fixed_text_weight)
        else:
            joint_features = self.semantic_anchor_guided_fusion(
                text_features, visual_features, shared_sample=shared_sample)


        visual_branch = torch.cat((self.v_preference, visual_features), dim=0)
        text_branch = torch.cat((self.t_preference, text_features), dim=0)
        joint_branch = torch.cat((self.id_preference, joint_features), dim=0)
        initial_representation = torch.cat(
            (visual_branch, text_branch, joint_branch), dim=1)

        propagated_embeddings = initial_representation
        all_embeddings = [propagated_embeddings]
        for i in range(self.n_ui_layers):
            propagated_embeddings = torch.sparse.mm(adj, propagated_embeddings)
            all_embeddings += [propagated_embeddings]
        representation = torch.stack(all_embeddings, dim=0).sum(dim=0)
        item_rep = representation[self.n_users:]
        user_branches = representation[:self.n_users]
        visual_user_rep = user_branches[:, :self.embedding_dim]
        text_user_rep = user_branches[:, self.embedding_dim: 2 * self.embedding_dim]
        joint_user_rep = user_branches[:, 2 * self.embedding_dim:]

        item_graph_features = item_rep
        for i in range(self.n_layers):
            item_graph_features = torch.sparse.mm(self.mm_adj, item_graph_features)
        item_rep = item_rep + item_graph_features

        modality_attention = F.softmax(self.theta, dim=0)
        user_rep = torch.cat((modality_attention[0] * visual_user_rep,
                              modality_attention[1] * text_user_rep,
                              modality_attention[2] * joint_user_rep), dim=1)
        return user_rep, item_rep, visual_features, text_features, joint_features

    def bpr_loss(self, users, pos_items, neg_items):
        pos_scores = torch.sum(torch.mul(users, pos_items), dim=1)
        neg_scores = torch.sum(torch.mul(users, neg_items), dim=1)

        maxi = F.logsigmoid(pos_scores - neg_scores)
        mf_loss = -torch.mean(maxi)

        return mf_loss

    @staticmethod
    def feature_consistency_constraint(x, y, alpha=2):
        return (x - y).norm(p=2, dim=1).pow(alpha).mean()


    def calculate_loss(self, interaction):
        self._eval_embeddings = None
        users = interaction[0]
        pos_items = interaction[1]
        neg_items = interaction[2]

        user_embeddings, item_embeddings, visual_feat, text_feat, joint_feat = self.forward(self.masked_adj)
        self.build_item_graph = False

        user_batch = user_embeddings[users]
        positive_items = item_embeddings[pos_items]
        negative_items = item_embeddings[neg_items]

        normalized_users = F.normalize(user_embeddings, dim=-1)
        normalized_items = F.normalize(item_embeddings, dim=-1)
        fcc_loss = self.feature_consistency_constraint(
            normalized_users[users], normalized_items[pos_items])

        bpr_loss = self.bpr_loss(user_batch, positive_items, negative_items)

        contrastive_items = torch.unique(pos_items)
        ccl_loss = self.cross_modal_contrastive_loss(
            visual_feat[contrastive_items],
            text_feat[contrastive_items],
            joint_feat[contrastive_items]
        )

        sdr_loss = self.semantic_diversity_regularization(
            visual_feat,
            text_feat,
            joint_feat
        )

        total_loss = (bpr_loss +
                      self.lambda_alignment * fcc_loss +
                      self.lambda_contrastive * ccl_loss +
                      self.lambda_orthogonal * sdr_loss)

        return total_loss

    def train(self, mode=True):
        # Calling eval() starts a new evaluation pass and thus a new shared draw.
        self._eval_embeddings = None
        return super().train(mode)

    def full_sort_predict(self, interaction):
        if self._eval_embeddings is None:
            with torch.no_grad():
                user_tensor, item_tensor, _, _, _ = self.forward(
                    self.norm_adj, shared_sample=True)
            self._eval_embeddings = (user_tensor, item_tensor)
        user_tensor, item_tensor = self._eval_embeddings

        temp_user_tensor = user_tensor[interaction[0], :]
        score_matrix = torch.matmul(temp_user_tensor, item_tensor.t())

        return score_matrix

