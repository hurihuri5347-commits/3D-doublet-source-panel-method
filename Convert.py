import numpy as np

def Convert(rO, rB, r):
    r  = np.reshape(r, (3,3))
    rP = np.matmul(r, (rB - rO))  # rO는 원점 이동 벡터, rB는 변환 전 좌표, r는 회전 행렬
    return rP