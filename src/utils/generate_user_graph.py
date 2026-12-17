#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
生成用户-用户图
基于用户-物品交互矩阵计算用户相似性，为SAGF提供用户-用户图结构
"""

import os
import numpy as np
import scipy.sparse as sp
from sklearn.metrics.pairwise import cosine_similarity
import pickle
import argparse

def generate_user_user_graph(interaction_matrix, k=40, similarity_threshold=0.1):
    """
    生成用户-用户图
    
    Args:
        interaction_matrix: 用户-物品交互矩阵 (scipy.sparse.coo_matrix)
        k: 每个用户保留的相似用户数量
        similarity_threshold: 相似性阈值，低于此值的连接将被过滤
    
    Returns:
        user_graph_dict: 用户图字典，格式为 {user_id: ([neighbor_ids], [weights])}
    """
    print(f"开始生成用户-用户图...")
    print(f"交互矩阵形状: {interaction_matrix.shape}")
    print(f"交互数量: {interaction_matrix.nnz}")
    
    # 转换为用户-物品矩阵
    user_item_matrix = interaction_matrix.tocsr()
    n_users = user_item_matrix.shape[0]
    
    print(f"计算用户相似性矩阵...")
    # 计算用户相似性矩阵
    user_similarity = cosine_similarity(user_item_matrix)
    
    # 将对角线设为0（排除自己）
    np.fill_diagonal(user_similarity, 0)
    
    print(f"构建用户图...")
    user_graph_dict = {}
    
    for user_id in range(n_users):
        # 获取当前用户的相似性分数
        similarities = user_similarity[user_id]
        
        # 过滤掉相似性低于阈值的用户
        valid_indices = np.where(similarities >= similarity_threshold)[0]
        valid_similarities = similarities[valid_indices]
        
        if len(valid_indices) > 0:
            # 按相似性排序，取top-k
            sorted_indices = np.argsort(valid_similarities)[::-1]
            top_k_indices = valid_indices[sorted_indices[:k]]
            top_k_similarities = valid_similarities[sorted_indices[:k]]
            
            # 存储邻居用户ID和权重
            user_graph_dict[user_id] = (top_k_indices.tolist(), top_k_similarities.tolist())
        else:
            # 如果没有相似用户，使用空列表
            user_graph_dict[user_id] = ([], [])
    
    print(f"用户图生成完成！")
    print(f"有邻居的用户数量: {sum(1 for neighbors, _ in user_graph_dict.values() if len(neighbors) > 0)}")
    print(f"平均邻居数量: {np.mean([len(neighbors) for neighbors, _ in user_graph_dict.values()]):.2f}")
    
    return user_graph_dict

def save_user_graph(user_graph_dict, output_path):
    """保存用户图到文件"""
    np.save(output_path, user_graph_dict)
    print(f"用户图已保存到: {output_path}")

def main():
    parser = argparse.ArgumentParser(description='生成用户-用户图')
    parser.add_argument('--data_path', type=str, required=True, help='数据路径')
    parser.add_argument('--dataset', type=str, required=True, help='数据集名称')
    parser.add_argument('--k', type=int, default=40, help='每个用户保留的相似用户数量')
    parser.add_argument('--threshold', type=float, default=0.1, help='相似性阈值')
    
    args = parser.parse_args()
    
    # 构建文件路径
    dataset_path = os.path.join(args.data_path, args.dataset)
    interaction_file = os.path.join(dataset_path, f'{args.dataset}.inter')
    output_file = os.path.join(dataset_path, 'user_graph_dict.npy')
    
    print(f"数据集路径: {dataset_path}")
    print(f"交互文件: {interaction_file}")
    print(f"输出文件: {output_file}")
    
    # 检查交互文件是否存在
    if not os.path.exists(interaction_file):
        print(f"错误：交互文件不存在: {interaction_file}")
        return
    
    # 读取交互数据
    print("读取交互数据...")
    try:
        # 假设交互文件格式为：user_id item_id rating timestamp
        data = np.loadtxt(interaction_file, dtype=int)
        users = data[:, 0]
        items = data[:, 1]
        
        # 重新映射用户和物品ID（从0开始）
        unique_users = np.unique(users)
        unique_items = np.unique(items)
        
        user_id_map = {old_id: new_id for new_id, old_id in enumerate(unique_users)}
        item_id_map = {old_id: new_id for new_id, old_id in enumerate(unique_items)}
        
        mapped_users = np.array([user_id_map[uid] for uid in users])
        mapped_items = np.array([item_id_map[iid] for iid in items])
        
        # 创建交互矩阵
        interaction_matrix = sp.coo_matrix(
            (np.ones(len(mapped_users)), (mapped_users, mapped_items)),
            shape=(len(unique_users), len(unique_items))
        )
        
        print(f"交互矩阵创建完成: {interaction_matrix.shape}")
        
    except Exception as e:
        print(f"读取交互数据失败: {e}")
        return
    
    # 生成用户-用户图
    user_graph_dict = generate_user_user_graph(
        interaction_matrix, 
        k=args.k, 
        similarity_threshold=args.threshold
    )
    
    # 保存用户图
    save_user_graph(user_graph_dict, output_file)
    
    print("用户-用户图生成完成！")

if __name__ == "__main__":
    main() 
