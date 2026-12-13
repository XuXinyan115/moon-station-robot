class MockAdapter:
    def undock(self): 
        print("  [动作] 正在出坞...")
        return True
    def move_to_grasp_pose(self): 
        print("  [动作] 机械臂移动至抓取位...")
        return True

class MockVision:
    def confirm_grasp(self): 
        print("  [视觉] 确认夹紧成功！")
        return {"ok": True}