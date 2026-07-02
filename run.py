"""
============================================
  自学习AI - 启动器
  选择你要运行的Demo
============================================
"""

def main():
    print("\n" + "=" * 50)
    print("  🤖 自学习神经网络 - Self-Learning AI")
    print("=" * 50)
    print("\n  请选择:")
    print("  1. XOR 异或学习（基础测试）")
    print("  2. 接球游戏（强化学习）")
    print("  3. 全部运行")
    print("  0. 退出")
    
    choice = input("\n  输入数字: ").strip()
    
    if choice == '1':
        from demo_xor import *
    elif choice == '2':
        from demo_game import *
    elif choice == '3':
        print("\n--- XOR Demo ---")
        from demo_xor import *
        print("\n--- 接球游戏 Demo ---")
        from demo_game import *
    else:
        print("  再见！")

if __name__ == "__main__":
    main()
