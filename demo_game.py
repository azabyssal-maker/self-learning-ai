"""
============================================
  Demo: AI 自学玩接球游戏
  AI 通过试错学习如何接住掉落的球
============================================
"""
from neuralnet import SelfLearningAI
import numpy as np
import time
import random

class CatchGame:
    """接球游戏环境"""
    def __init__(self, width=10):
        self.width = width
        self.ball_x = 0
        self.ball_y = 0
        self.paddle_x = width // 2
        self.score = 0
        self.game_over = False
    
    def reset(self):
        self.ball_x = random.randint(0, self.width - 1)
        self.ball_y = 0
        self.paddle_x = self.width // 2
        self.score = 0
        self.game_over = False
        return self._get_state()
    
    def _get_state(self):
        """返回状态: [球x, 球y, 板子x]"""
        # 归一化到 0~1
        return np.array([
            self.ball_x / self.width,
            self.ball_y / self.width,
            self.paddle_x / self.width
        ])
    
    def step(self, action):
        """
        动作: 0=左移, 1=不动, 2=右移
        返回: (新状态, 奖励, 结束)
        """
        # 移动板子
        if action == 0:
            self.paddle_x = max(0, self.paddle_x - 1)
        elif action == 2:
            self.paddle_x = min(self.width - 1, self.paddle_x + 1)
        
        # 球下落
        self.ball_y += 1
        
        # 判断是否到底
        if self.ball_y >= self.width - 1:
            if abs(self.ball_x - self.paddle_x) <= 1:
                self.score += 1
                reward = 1.0
                # 新球
                self.ball_x = random.randint(0, self.width - 1)
                self.ball_y = 0
            else:
                reward = -1.0
                self.game_over = True
        else:
            # 每步小奖励，鼓励靠近球
            dist = abs(self.ball_x - self.paddle_x)
            reward = 0.1 if dist <= 2 else -0.1
        
        return self._get_state(), reward, self.game_over


def train_ai(episodes=2000):
    """训练AI"""
    game = CatchGame(width=8)
    ai = SelfLearningAI(input_size=3, output_size=3)
    ai.build_brain(hidden_layers=[20, 20])
    ai.brain.summary()
    
    scores = []
    best_score = 0
    
    print("\n🎮 开始训练AI接球...\n")
    
    for episode in range(episodes):
        state = game.reset()
        total_reward = 0
        steps = 0
        
        while True:
            steps += 1
            # AI 选择动作（加了随机探索）
            epsilon = max(0.01, 0.5 * (1 - episode / episodes))
            if random.random() < epsilon:
                action = random.randint(0, 2)
            else:
                action, _ = ai.think(state)
            
            next_state, reward, done = game.step(action)
            
            # 记住经验
            ai.remember(state, action, reward, next_state, done)
            
            state = next_state
            total_reward += reward
            
            if done:
                break
        
        # 每隔一段时间回放学习
        if episode % 5 == 0:
            ai.replay(batch_size=min(64, len(ai.memory)), epochs=3)
        
        scores.append(game.score)
        if game.score > best_score:
            best_score = game.score
        
        if (episode + 1) % 200 == 0:
            avg_score = np.mean(scores[-100:]) if len(scores) >= 100 else np.mean(scores)
            print(f"  Episode {episode+1}/{episodes} | 最近100局均分: {avg_score:.2f} | 最高: {best_score}")
    
    print(f"\n🏆 训练完成！最高分: {best_score}")
    ai.save("catch_game_ai.json")
    return ai, game


def watch_ai_play(ai, game, rounds=5):
    """观看AI玩游戏"""
    print("\n👀 观看AI表演:\n")
    symbols = ['←', '·', '→']
    
    for r in range(rounds):
        state = game.reset()
        score = 0
        print(f"--- 第 {r+1} 局 ---")
        
        while True:
            # 显示游戏画面
            display = ['_'] * game.width
            display[game.ball_x] = '●'
            display[game.paddle_x] = '▬'
            print(f"  {''.join(display)}  (球y:{game.ball_y})")
            
            action, _ = ai.think(state)
            state, reward, done = game.step(action)
            
            if done:
                print(f"  得分: {game.score}")
                break
            time.sleep(0.3)
    
    print("\n✅ 表演结束！")


if __name__ == "__main__":
    print("=" * 50)
    print("  自学习AI - 接球游戏")
    print("=" * 50)
    
    trained_ai, game = train_ai(episodes=1500)
    watch_ai_play(trained_ai, game, rounds=3)
