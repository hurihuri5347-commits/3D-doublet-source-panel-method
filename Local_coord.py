import numpy as np
from Convert import Convert
from Panel import Panel

def Local_coord(geom,collocation,V_inf,alpha):
    r = np.zeros((geom.shape[0]-1, geom.shape[1]-1, 9))  # 회전행렬 저장
    S = np.zeros((geom.shape[0]-1, geom.shape[1]-1))     # 패널 면적 저장
    Lc = np.zeros((geom.shape[0]-1, geom.shape[1]-1, 12))   # 로컬 좌표계에서 콜로케이션 포인트 좌표 저장
    sig = np.zeros((geom.shape[0]-1, geom.shape[1]-1))    # 패널 시그마 값 저장
    uInf = V_inf * np.cos(alpha)
    wInf = V_inf * np.sin(alpha)
    Vinf_vec = np.array([uInf, 0.0, wInf])
    Ns,Nc,_ = geom.shape
    
    for i in range(Ns-1):
        for j in range(Nc-1):
            P1 = geom[i,j,:]
            P2 = geom[i+1,j,:]
            P3 = geom[i+1,j+1,:]
            P4 = geom[i,j+1,:]  # 코너점은 반시계방향
            P0 = collocation[i,j,:]

            # 회전행렬
            r[i,j,:], S[i,j] = Panel(P1,P2,P4,P3)

            eu, ev, ew = r[i,j,0:3], r[i,j,3:6], r[i,j,6:9]
            sig[i,j] = - np.dot(ew, Vinf_vec)   # 부호 수정

            # 패널 좌표 로컬 좌표계 변환
            Lc[i,j,0:3] = Convert(P0,P1,r[i,j,:])
            Lc[i,j,3:6] = Convert(P0,P2,r[i,j,:]) 
            Lc[i,j,6:9] = Convert(P0,P4,r[i,j,:]) 
            Lc[i,j,9:12] = Convert(P0,P3,r[i,j,:]) 
    
    return r, S, Lc, sig
