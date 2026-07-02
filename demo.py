from ai_core import NeuralNet
import random, math, time

# ===========================================
#  Demo 1: XOR
# ===========================================
def demo_xor():
    print("\n" + "="*45)
    print("  Demo 1: XOR 异或学习")
    print("="*45)
    
    x = [[0,0],[0,1],[1,0],[1,1]]
    y = [[0],[1],[1],[0]]
    
    ai = NeuralNet("XOR Learner")
    ai.add(2, 6, 'relu')
    ai.add(6, 6, 'relu')
    ai.add(6, 1, 'sigmoid')
    ai.summary()
    
    print("  Training...\n")
    ai.train(x, y, epochs=2000, lr=0.05)
    
    print("\n  Results:")
    for i in range(4):
        p = ai.predict_one(x[i])[0]
        ok = "✓" if abs(p - y[i][0]) < 0.5 else "✗"
        print(f"    [{x[i][0]}, {x[i][1]}] -> {p:.4f} (expect {y[i][0]}) {ok}")
    
    ai.save("/root/Documents/Codex/2026-06-26/hi/MyAI/xor_model.json")


# ===========================================
#  Demo 2: Catch Game (Reinforcement Learning)
# ===========================================
class CatchGame:
    def __init__(self, size=8):
        self.size = size
        self.reset()
    def reset(self):
        self.bx = random.randint(0, self.size-1)
        self.by = 0
        self.p = self.size // 2
        self.score = 0
        self.over = False
        return [self.bx/self.size, self.by/self.size, self.p/self.size]
    def step(self, a):
        if a == 0: self.p = max(0, self.p-1)
        elif a == 2: self.p = min(self.size-1, self.p+1)
        self.by += 1
        if self.by >= self.size:
            if abs(self.bx - self.p) <= 1:
                self.score += 1
                self.bx = random.randint(0, self.size-1)
                self.by = 0
                return [self.bx/self.size, self.by/self.size, self.p/self.size], 1.0, False
            else:
                return [self.bx/self.size, self.by/self.size, self.p/self.size], -1.0, True
        dist = abs(self.bx - self.p)
        r = 0.1 if dist <= 1 else (0.0 if dist <= 2 else -0.1)
        return [self.bx/self.size, self.by/self.size, self.p/self.size], r, False
    def render(self):
        d = ['_'] * self.size
        d[self.bx] = '●'
        d[self.p] = '▬'
        return ''.join(d)


def demo_rl():
    print("\n" + "="*45)
    print("  Demo 2: 强化学习 - 接球")
    print("="*45)
    
    game = CatchGame(8)
    brain = NeuralNet("Catch AI")
    brain.add(3, 20, 'relu')
    brain.add(20, 20, 'relu')
    brain.add(20, 3, 'linear')
    brain.summary()
    
    memory = []
    print("  Training...\n")
    
    for ep in range(3000):
        s = game.reset()
        while True:
            eps = max(0.05, 0.5 * (1 - ep / 2000))
            if random.random() < eps:
                a = random.randint(0, 2)
            else:
                q = brain.predict_one(s)
                a = q.index(max(q))
            ns, r, d = game.step(a)
            memory.append((s, a, r, ns, d))
            if len(memory) > 10000: memory.pop(0)
            s = ns
            if d: break
        
        if len(memory) >= 64 and ep % 10 == 0:
            batch = random.sample(memory, 64)
            for _ in range(2):
                for s_, a_, r_, ns_, d_ in batch:
                    q = brain.predict_one(s_)
                    if d_:
                        q[a_] = r_
                    else:
                        nq = brain.predict_one(ns_)
                        q[a_] = r_ + 0.9 * max(nq)
                                        # Train with 3 outputs - need matrix format
                    x_input = [s_]
                    # q is shape [3], make it [1,3]
                    y_target = [q]
                    # print(f"  Train: x={len(x_input)}x{len(x_input[0])}, y={len(y_target)}x{len(y_target[0])}")
                    brain.train(x_input, y_target, epochs=1, lr=0.003, verbose=False)
        
        if (ep+1) % 500 == 0:
            # Quick test
            ts = game.reset(); ts_score = 0
            while True:
                q = brain.predict_one(ts)
                ts, _, td = game.step(q.index(max(q)))
                if td:
                    ts_score = game.score
                    break
            print(f"    Episode {ep+1}/3000 | Test score: {ts_score}")
    
    print("\n  Watch AI play:")
    for r in range(3):
        s = game.reset()
        print(f"\n  Round {r+1}:")
        for _ in range(15):
            q = brain.predict_one(s)
            a = q.index(max(q))
            s, _, d = game.step(a)
            print(f"    {game.render()}  y:{game.by}")
            if d: break
        print(f"    Score: {game.score}")
    
    brain.save("/root/Documents/Codex/2026-06-26/hi/MyAI/catch_model.json")


# ===========================================
#  Run all
# ===========================================
if __name__ == "__main__":
    print("🤖 Self-Learning Neural Network (Pure Python)")
    demo_xor()
    print("\n" + "="*45)
    demo_rl()
    print("\n" + "="*45)
    print("  All demos complete!")
