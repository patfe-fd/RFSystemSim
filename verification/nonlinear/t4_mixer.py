"""Test 4: ideal mixer envelope formula y_IF = g/2 a_RF conj(a_LO) vs passband multiply + low-pass."""
import numpy as np
g = 1.7
fs, T = 16e9, 1e-6
t = np.arange(int(fs*T))/fs

def lowpass(x, fcut):
    X = np.fft.fft(x); f = np.fft.fftfreq(len(x), 1/fs)
    X[np.abs(f) > fcut] = 0
    return np.fft.ifft(X).real

def check(fR, fL, aR, aL):
    rf = np.real(aR*np.exp(2j*np.pi*fR*t)); lo = np.real(aL*np.exp(2j*np.pi*fL*t))
    ifp = lowpass(g*rf*lo, 300e6)
    fIF = fR - fL
    if fIF >= 0:   # IF frame phi_RF - phi_LO
        env = g/2*aR*np.conj(aL); fr = fIF
    else:          # positive-frequency IF frame phi_LO - phi_RF -> conjugate
        env = g/2*np.conj(aR)*aL; fr = -fIF
    ife = np.real(env*np.exp(2j*np.pi*fr*t))
    return np.max(abs(ifp-ife))

aR, aL = 0.3*np.exp(0.7j), 1.2*np.exp(-0.4j)
print("RF above LO (high-side IF) err:", check(1.05e9, 1.0e9, aR, aL))
print("RF below LO (conj formula) err:", check(0.95e9, 1.0e9, aR, aL))
# naive formula for RF<LO taken as positive-frequency envelope -> wrong phase sign
rf = np.real(aR*np.exp(2j*np.pi*0.95e9*t)); lo = np.real(aL*np.exp(2j*np.pi*1e9*t))
naive = np.real(g/2*aR*np.conj(aL)*np.exp(2j*np.pi*50e6*t))
print("RF below LO, naive formula on +50MHz frame err:", np.max(abs(lowpass(g*rf*lo, 300e6)-naive)))

# --- homodyne FMCW in chirp frame
f0, S, tau, A, th = 1e9, 100e6/1e-6, 50e-9, 0.2, 0.3
phi = lambda tt: 2*np.pi*(f0*tt + 0.5*S*tt**2)
rf = A*np.cos(phi(t-tau)+th); lo = np.cos(phi(t))
ifp = lowpass(g*rf*lo, 100e6)
aRt = A*np.exp(1j*th)*np.exp(-2j*np.pi*(f0+S*t)*tau)*np.exp(1j*np.pi*S*tau**2)  # concept 3.3 delay
print("delay-formula phase identity err:",
      np.max(abs(np.angle(aRt/(A*np.exp(1j*th))*np.exp(-1j*(phi(t-tau)-phi(t)))))))
ife = np.real(g/2*aRt*np.conj(1.0))
print("homodyne real-mixer beat err:", np.max(abs(ifp-ife)))
# beat frequency of the complex IF: d/dt angle
fb = np.diff(np.unwrap(np.angle(aRt)))*fs/2/np.pi
print("complex beat freq (MHz):", fb.mean()/1e6, " expected -S*tau =", -S*tau/1e6)
# IQ: Q branch with LO_Q = Re{-j e^{j phi}} = sin(phi)
ifq = lowpass(g*rf*np.sin(phi(t)), 100e6)
print("Q-branch = Re{g/2 a_RF conj(-j)} = -Im{g/2 a_RF} err:",
      np.max(abs(ifq - np.real(g/2*aRt*np.conj(-1j)))))
m = slice(len(t)//10, -len(t)//10)
print("homodyne err (central 80%, excl. FFT-lowpass edge leakage):", np.max(abs(ifp-ife)[m]),
      " Q:", np.max(abs(ifq - np.real(g/2*aRt*np.conj(-1j)))[m]))
