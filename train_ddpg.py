import os
import time
import numpy as np
import torch
import matplotlib.pyplot as plt
from collections import deque
import json
import csv
from datetime import datetime

# 导入自定义模块
from DDPG import DDPGAgent
from env_simplified import SimplifiedMultiUAVEnvironment

def convert_soft_to_hard_allocation(allocation_soft, num_uavs, num_users):
    """将软分配转换为硬分配"""
    allocation_hard = torch.zeros_like(allocation_soft)
    for user_id in range(num_users):
        user_probs = allocation_soft[:, user_id]
        best_uav = torch.argmax(user_probs)
        allocation_hard[best_uav, user_id] = 1.0
    return allocation_hard

def save_actions_to_json(episode, actions_history, save_dir='action_logs'):
    """
    保存episode的所有动作到JSON文件
    
    Args:
        episode: episode编号
        actions_history: 动作历史列表 [{step: int, actions: dict}, ...]
        save_dir: 保存目录
    
    保存的动作格式说明:
        - user_competition_probs: 硬分配后的0/1数组
        - offloading_ratios: 卸载比例 [0, 1]
        - movement_direction: 转换后的弧度 [0, 2π]
        - movement_distance: 转换后的实际距离（米）
    """
    # 创建保存目录
    os.makedirs(save_dir, exist_ok=True)
    
    # 文件名
    filename = f'episode_{episode}_actions.json'
    filepath = os.path.join(save_dir, filename)
    
    # 转换numpy数组为list（JSON可序列化）
    serializable_history = []
    for step_data in actions_history:
        step_dict = {
            'step': step_data['step'],
            'actions': {}
        }
        
        for uav_key, action_dict in step_data['actions'].items():
            step_dict['actions'][uav_key] = {
                # 硬分配（0/1）
                'user_competition_probs': action_dict['user_competition_probs'].tolist(),
                # 卸载比例
                'offloading_ratios': action_dict['offloading_ratios'].tolist(),
                # 转换后的弧度
                'movement_direction': float(action_dict['movement_direction']),
                # 转换后的实际距离（米）
                'movement_distance': float(action_dict['movement_distance'])
            }
        
        serializable_history.append(step_dict)
    
    # 保存到JSON
    save_data = {
        'episode': episode,
        'total_steps': len(actions_history),
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'actions': serializable_history
    }
    
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(save_data, f, indent=2, ensure_ascii=False)
    
    print(f"  ✓ 动作已保存到: {filepath}")

def train_ddpg(config):
    """主训练函数"""
    print("=== 初始化多无人机DDPG训练 ===")
    
    # 创建环境
    env = SimplifiedMultiUAVEnvironment(
        num_uavs=config['num_uavs'], 
        num_users=config['num_users'],
        trajectory_file="user_trajectories.json"
    )
    
    # 创建智能体
    agent = DDPGAgent(
        n_uavs=config['num_uavs'],
        n_users=config['num_users'],
        lr_actor=config['lr_actor'],
        lr_critic=config['lr_critic'],
        gamma=config['gamma'],
        tau=config['tau'],
        max_distance=config['max_distance']
    )
    
    
    print(f"环境: {config['num_uavs']}无人机, {config['num_users']}用户")
    print(f"训练episodes: {config['max_episodes']}")
    print(f"设备: {agent.device}")
    
    # 训练循环
    start_time = time.time()
    
    # 初始化CSV文件（每次训练都创建新文件）
    csv_file = 'training_history.csv'
    
    # 构建CSV列名
    fieldnames = ['episode', 'reward', 'task_energy','transmission_energy', 'movement_energy', 'steps']
    
    # 为每个无人机添加列
    for uav_id in range(config['num_uavs']):
        fieldnames.append(f'uav_{uav_id}_delay')
    
    # 创建新文件并写入表头
    with open(csv_file, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
    print(f"创建新的训练记录文件: {csv_file}")

    
    for episode in range(config['max_episodes']):
        # 重置环境
        state = env.reset()
        episode_reward = 0
        episode_steps = 0
        episode_task_energy = 0
        episode_transmission_energy = 0
        episode_movement_energy = 0
        actions_history = []
        # 为每个无人机单独累加时延
        uav_delays = [0] * config['num_uavs']
        
        # 重置噪声
        agent.reset_noise()  # 新增
        
        for step in range(config['max_steps_per_episode']):
            # 选择动作
            allocation, offloading, motion = agent.select_action(
                state, 
                add_noise=True,
                hard=False  # 训练时使用软分配
            )
            allocation_hard = convert_soft_to_hard_allocation(allocation, env.num_uavs, env.num_users)
            # 构建环境动作格式
            actions = {}
            for uav_id in range(env.num_uavs):
                actions[f'uav_{uav_id}'] = {
                    'user_competition_probs': allocation_hard[uav_id].cpu().numpy(),
                    'offloading_ratios': offloading[uav_id].cpu().numpy(),
                    'movement_direction': motion[uav_id, 1].item() * np.pi,  # 转换为弧度
                    'movement_distance': motion[uav_id, 0].item() * agent.max_distance
                }

            if episode % 10 == 0:
                actions_history.append({
                    'step': step,
                    'actions': actions.copy()  # 这里保存的就是转换后的值
                })
            
            # 环境步进
            next_state, rewards, done, info = env.step(actions)

            raw_metrics = info.get('raw_metrics', {})
            
            # 累加总体能耗
            episode_task_energy += sum([raw_metrics[f'uav_{i}']['actual_task_energy_raw'] for i in range(env.num_uavs)])
            episode_transmission_energy += sum([raw_metrics[f'uav_{i}']['actual_transmission_energy_raw'] for i in range(env.num_uavs)])
            episode_movement_energy += sum([raw_metrics[f'uav_{i}']['uav_movement_energy_raw'] for i in range(env.num_uavs)])
            
            
            # 为每个无人机单独累加时延（任务时延+移动时延）
            for uav_id in range(env.num_uavs):
                uav_delays[uav_id] += raw_metrics[f'uav_{uav_id}']['delay_raw']
            
            # 计算总奖励
            total_reward = rewards
            episode_reward += total_reward
            episode_steps += 1
            
            # 存储经验
            # 将动作转换为tensor格式用于存储
            action_tensors = (
                allocation.detach(),
                offloading.detach(), 
                motion.detach()
            )
            
            agent.replay_buffer.push(
                state, action_tensors, total_reward, next_state, done
            )
            
            # 训练
            actor_loss, critic_loss = None, None
            if len(agent.replay_buffer) >= config['batch_size']:
                actor_loss, critic_loss = agent.train_step(config['batch_size'])
            
            state = next_state
            
            if done:
                break
        agent.decay_noise() 
        # 构建本episode的数据行
        if episode % 10 == 0:
            print(f"\n保存Episode {episode}的动作数据...")
            save_actions_to_json(episode, actions_history)
        row_data = {
            'episode': episode,
            'reward': round(episode_reward, 4),
            'task_energy': round(episode_task_energy, 4),
            'movement_energy': round(episode_movement_energy, 4),
            'transmission_energy': round(episode_transmission_energy, 4),
            'steps': episode_steps
        }
        
        # 添加每个无人机的总时延
        for uav_id in range(config['num_uavs']):
            row_data[f'uav_{uav_id}_delay'] = round(uav_delays[uav_id], 6)
        
        # 直接追加到CSV文件
        with open(csv_file, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writerow(row_data)
        
        # 打印信息（包含每个无人机的时延）
        uav_delays_str = ", ".join([f"UAV{i}={uav_delays[i]:.4f}" 
                                     for i in range(config['num_uavs'])])
        print(f"第{episode}回合：奖励={episode_reward:.2f}, "
              f"任务能耗={episode_task_energy:.2f}, "
              f"移动能耗={episode_movement_energy:.2f}")
        print(f"  各UAV总时延: {uav_delays_str}")
    
    print(f"\n训练完成！数据已保存到 {csv_file}")


def main():
    """主函数"""
    # 训练配置
    config = {
        # 环境参数
        'num_uavs': 2,
        'num_users': 5,
        
        # 训练参数
        'max_episodes': 200,
        'max_steps_per_episode': 40,
        'batch_size': 64,
        
        # 网络参数
        'lr_actor': 1e-4,
        'lr_critic': 1e-3,
        'gamma': 0.99,
        'tau': 0.005,
        'max_distance': 20,
    }
    
    print("开始DDPG多无人机训练...")
    print(f"配置: {json.dumps(config, indent=2, ensure_ascii=False)}")
    
    # 开始训练
    train_ddpg(config)


if __name__ == "__main__":
    # 设置随机种子
    torch.manual_seed(42)
    np.random.seed(42)
    
    # 开始训练
    main()