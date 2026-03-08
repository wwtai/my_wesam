import torch

@torch.no_grad()
def ema_update(teacher, student, m=0.999):
    """
    使用 Exponential Moving Average (EMA) 更新 teacher 参数

    teacher: 教师模型(参数不参与训练)
    student: 学生模型(通过反向传播正常训练)
    m: EMA 动量系数， 越接近 1 表示 teacher 更新越慢、越稳定
    """
    for pt, ps in zip(teacher.parameters(), student.parameters()):
        # EMA 更新公式
        # pt = m * pt + (1 - m) * ps
        # - teacher 参数相当于 student 参数的"指数滑动平均"
        # - teacher 相当于 student 的时间滑动平均版本
        pt.data.mul_(m).add_(ps.data, alpha=1-m)
