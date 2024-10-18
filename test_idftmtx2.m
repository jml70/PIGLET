%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% test inverse discrete Fourier transform matrix

P           = 33;
Q           = 65;

%% evaluate fourier transform
rho         = randn(P,Q);
%rho_p       = xcorr(ones((P+1)/2,1));
%rho_q       = xcorr(ones(1,(Q+1)/2));
%rho         = rho_p.*rho_q / (P*Q);

f           = randn(P,Q);
F           = fft2(f);
frho        = f.*rho;

%% evaluate 
tic;
[Lambda,ij] = idftmtx2(rho);
toc;
frho_conv   = reshape(2*real(Lambda * F(ij(:,1))), [P Q]);

W_pos       = Lambda' * Lambda;
W_neg       = Lambda.'* Lambda;

norm(real(frho-frho_conv))
norm(imag(frho-frho_conv))

%% compare
figure(1);
clf;
plot(frho, frho_conv, '.');
