import numpy as np

def Aero_Force(Ns,Nc,geom,collocation,r,vInf,S,mu,cRoot,cTip,b,alpha,sig):
    Ns = 2*(Ns-1)
    # initialize
    Cp = np.zeros([Ns,Nc-1])
    dL = np.zeros([Ns,Nc-1])
    dD = np.zeros([Ns,Nc-1])
    data = np.zeros(((Ns)*(Nc-1),6))  # x,y,z,u,v,w
    CL = 0
    CD = 0
    CM = 0

    drl = np.zeros(3)

    uInf = vInf * np.cos(alpha)
    wInf = vInf * np.sin(alpha)

    for i in range(Ns):
        for j in range(Nc-1):
            #각 패널의 양력, 항력 계산
            i1 = i-1
            i2 = i+1
            j1 = j-1
            j2 = j+1

            if(i==0):
                i1 = i
            if(i==Ns-1):
                i2 = i 
            if(j==0):
                j1 = j
            if(j==Nc-2):
                j2 = j
            
            rF = 0.5*(geom[i+1,j,:]+geom[i+1,j+1,:])  # 패널 앞 중심
            rR = 0.5*(geom[i,j,:]+geom[i,j+1,:])      # 패널 뒤 중심
            rFF = collocation[i2,j,:]-rF          # 패널 앞 중심에서 앞 패널 콜로케이션 포인트 벡터
            rRR = collocation[i1,j,:]-rR          # 패널 뒤 중심에서 뒤 패널 콜로케이션 포인트 벡터

            dF = np.linalg.norm(rFF)
            dR = np.linalg.norm(rRR)
            dPanel = np.linalg.norm(rR - rF)

            dl = dF + dR + dPanel

            if(i ==0):
                dl = dPanel/2 + dF
            if(i == Ns-1):
                dl = dPanel/2 + dR
            
            ql = (mu[i2,j] - mu[i1,j])/dl  # 패널 앞뒤 더블렛 강도 차이로부터 선형 속도 계산

            drl[:] = collocation[i,j2,:] - collocation[i,j1,:] # 좌우 콜로케이션 포인트 벡터
            dm = np.linalg.norm(drl)

            qm = (mu[i,j2] - mu[i,j1])/dm  # 패널 좌우 더블렛 강도 차이로부터 선형 속도 계산
            ql    = ql + qm*(drl[0]**2 + drl[2]**2)/dm
            qm    = qm*(drl[1]**2 + drl[2]**2)/dm
            
            Q_inf = np.array([np.cos(alpha)*vInf,0,np.sin(alpha)*vInf])
            eu = r[i,j,0:3]
            ev = r[i,j,3:6]
            ew = r[i,j,6:9]
            Q_u = np.dot(Q_inf,eu)
            Q_v = np.dot(Q_inf,ev)
            Q_w = np.dot(Q_inf,ew)
            #print("Q_u =",Q_u)
            #print("Q_v =",Q_v)
            #print("Q_w =",Q_w)
            Q_inf = np.array([Q_u,Q_v,Q_w])
            Q_inf = np.linalg.norm(Q_inf)
            #print("Q_inf =",Q_inf)
            Q_k = np.array([ql, qm, sig[i,j]])
            #print("Q_k =",Q_k)
            data[i*(Nc-1)+j,3] = Q_k[0]
            data[i*(Nc-1)+j,4] = Q_k[1]
            data[i*(Nc-1)+j,5] = Q_k[2]
            Q_k = Q_inf + Q_k
            Q_k = np.linalg.norm(Q_k)
            #print("Q_k =",Q_k)
            Cp[i,j] = 1 - Q_k**2 / Q_inf**2
            #print("Cp[",i,",",j,"] =",Cp[i,j])
            data[i*(Nc-1)+j,0:3] = collocation[i,j,:]
            
    # Compute mean aerodynamic chord
    lam   = cTip/cRoot
    cMean = (2*cRoot/3)*(1+lam+lam**2)/(1+lam)
    
    # Compute force coefficient
    CL = CL/(0.5*(cRoot+cTip)*b)
    CD = CD/(0.5*(cRoot+cTip)*b)
    CM = CM/(0.5*(cRoot+cTip)*b*cMean)
                
    np.savetxt("vector_field.csv", data, delimiter=",", header="x,y,z,u,v,w", comments='')

    return Cp, CL, CD, CM