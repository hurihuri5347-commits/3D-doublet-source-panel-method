import numpy as np
from Influence import Influence
from Local_coord import Local_coord
from Convert import Convert
from Panel import Panel

def Build_A_RHS(geom,Lc,r,collocation_point,wake_grid,wake_panels,source_s):
    Ns,Nc,_ = geom.shape
    A = np.zeros(( (Ns-1)*(Nc-1), (Ns-1)*(Nc-1) ))
    RHS = np.zeros( ( (Ns-1)*(Nc-1), 1) )
    Lc_wake = np.zeros((wake_panels-1, Ns-1, 12))  # wake 패널의 로컬 좌표계에서 콜로케이션 포인트 좌표 저장
    A_wake = np.zeros(Ns-1)
    rhs = np.zeros((Ns-1)*(Nc-1))
    s = -1
    Dub_wake = 0
    Sig_wake = 0
    
    for i in range(Ns-1):
        for j in range(Nc-1):
             s = s+1 # span panel index
             c = -1
             for i1 in range(Ns-1):
                  for j1 in range(Nc-1):
                        c = c+1 # chord panel index
                        Dub_wake_total = 0
                        Dub_wake = 0
                        if(i==i1 and j==j1):
                            A[s,c] = 0.5  # 자기항 -0.5 처리 (morino)
                        else:
                            # wake 패널 영향계수 계산
                            if(j1 == Nc-2):
                                 for y in range(wake_panels-1):
                                    p1 = wake_grid[y,i1,:]
                                    p2 = wake_grid[y+1,i1,:]
                                    p3 = wake_grid[y+1,i1+1,:]
                                    p4 = wake_grid[y,i1+1,:]
                                    P0_wake = (p1+p2+p3+p4)/4 # wake 패널의 콜로케이션 포인트

                                    r_wake ,s_wake= Panel(p1,p2,p4,p3)  # 회전행렬

                                    Lc_wake[y,i1,0:3] = Convert(P0_wake,p1,r_wake)
                                    Lc_wake[y,i1,3:6] = Convert(P0_wake,p2,r_wake)
                                    Lc_wake[y,i1,6:9] = Convert(P0_wake,p4,r_wake)
                                    Lc_wake[y,i1,9:12] = Convert(P0_wake,p3,r_wake)

                                    TE_col_local = Convert(P0_wake,collocation_point[i1,0,:],r_wake) 

                                    Dub_wake, Sig_wake = Influence(TE_col_local, Lc_wake[y,i1,:])
                                    Dub_wake_total = Dub_wake_total + Dub_wake

                            Body_col_local = Convert(collocation_point[i,j,:],collocation_point[i1,j1,:],r[i1,j1,:])
                            Dub,Sig = Influence(Body_col_local,Lc[i1,j1,:])
                            A[s,c] = Dub + Dub_wake_total
                            rhs[s] = rhs[s]+Sig*source_s[i1,j1]  

    return A, rhs      

    
