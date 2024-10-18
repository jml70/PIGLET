%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% test inverse discrete Fourier transform matrix

M           = 32;
N           = 2*M+1;

%% evaluate fourier transform after weighting
rho         = randn(N,1);
f           = randn(N,1);
frho        = f.*rho;
F           = fft(f);

%% evaluate convolution
[Lambda,j]  = idftmtx(rho);
F_trunc     = F(j,1);
frho_conv   = 2*real(Lambda * F_trunc);

%% check
norm(frho-frho_conv)