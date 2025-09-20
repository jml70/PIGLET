%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% test interpolation of periodic data using nonuniform inverse Fourier
% transform nuift2grid
cd ..
makepath
cd testing
%% input
N       = [65 33];
ksize   = [7 7];
sigma   = 3;
domain  = [2.8 3.6];
n_pts   = 1e4;
n_trans = 128; % number of separate inverse transforms
n_repeat= 50;
useGPU  = false;
useSingle=false;
tol     = 1e-6;

%% create grid
x1vec   = (0:N(1)-1)/N(1) * domain(1);
x2vec   = (0:N(2)-1)/N(2) * domain(2);
k1vec   = ifftshift(-(N(1)-1)/2 : (N(1)-1)/2) * 2*pi/domain(1);
k2vec   = ifftshift(-(N(2)-1)/2 : (N(2)-1)/2) * 2*pi/domain(2);

% random points on domain
x_interp= rand(n_pts,2) * diag(domain) * 2 - domain/2;
% shift them so they are away from edges
%edgecut = domain * 3 ./ N;
%x_interp= x_interp.*(domain-edgecut)./domain + edgecut/2;

[x1m,x2m]=ndgrid(x1vec,x2vec);

%% create a signal and interpolate it
%f       = randn(N);
%G       = fspecial('gaussian', ksize, sigma);
%f       = imfilter(f, G, 'circular');
phi1    = rand()*2*pi;
phi2    = rand()*2*pi;  
f       = sin(k1vec(2) .* x1vec(:) + phi1) .* cos(k2vec(3).*x2vec + phi2);

f_pad   = padarray(f,N,'circular','both');
x1pad   = [x1vec-domain(1), x1vec, x1vec+domain(1)];
x2pad   = [x2vec-domain(2), x2vec, x2vec+domain(2)];

tic;

f_interp= interpn(x1pad, x2pad, f_pad, x_interp(:,1), x_interp(:,2), 'spline');
t_spline= toc;
fprintf('spline took %0.3f seconds\n', t_spline);

%% evaluate DFT and IDFT
f_nd    = f .* reshape(1:n_trans, 1, 1, []);
f_interp_nd= f_interp .* (1:n_trans);
DFT     = fft2(f);
DFT_nd  = fft(fft(f_nd, [], 1), [], 2);

% change precision
if useSingle
    DFT=single(DFT);
    DFT_nd=single(DFT_nd);
    f_nd=single(f_nd);
    f_interp_nd=single(f_interp_nd);
    x_interp=single(x_interp);
    k1vec=single(k1vec);
    k2vec=single(k2vec);
end

tic;
for n = 1 : n_repeat
    f_idft  = finuift2grid(k1vec, k2vec, DFT, x_interp, tol, 'UseGPU', useGPU);
end
t_idft  = toc/n_repeat;
f_reg   = reshape(finuift2grid(k1vec, k2vec, DFT, [x1m(:) x2m(:)]), size(x1m));
fprintf('finuift2 took %0.3f seconds\n', t_idft);

tic;
for n = 1 : n_repeat
    f_idft2 = finuift2grid(k1vec, k2vec, DFT_nd, x_interp, tol, 'UseGPU', useGPU);
end
t_idft2 = toc/n_repeat;
fprintf('finuift2 x %d took %0.3f seconds, %0.2fx speedup\n', n_trans, t_idft2, t_idft*n_trans/t_idft2);

tic;
for n = 1 : n_repeat
    f_cmcl  = nuift2grid(k1vec, k2vec, DFT,  x_interp, tol);
end
t_cmcl  = toc/n_repeat;
fprintf('nuift2 took %0.3f seconds\n', t_cmcl);

tic;
%for n = 1 : n_repeat
    for p = 1 : n_trans
        f_cmcl2 = nuift2grid(k1vec, k2vec, DFT_nd(:,:,p), x_interp, tol);
    end
%end
t_cmcl2 = toc;%/n_repeat;
fprintf('nuift2 x %d took %0.3f seconds\n', n_trans, t_cmcl2);
fprintf('serial nuift2 is %0.3f times slower than parallel finuift2\n', t_cmcl2/t_idft2);

f_idft  = real(f_idft(:,1));

%% report discrepancy
f_error = f_idft - f_interp;
f_error2= f_idft2- f_interp_nd;
f_RMS   = rms(f_interp);
f_RMSE  = rms(f_error);
f_RMSE2 = rms(f_error2(:));
SNR     = (f_RMS/f_RMSE)^2;
SNR_dB  = 10*log10(SNR);
fprintf('RMS residual: %g (%g)\n', f_RMSE, f_RMSE2);
fprintf('RMS signal:   %g\n', f_RMS);
fprintf('SNR:          %g = %g dB\n', SNR, SNR_dB);

%% compare spline to Fourier interpolation
figure(1);
clf;
plot(f_interp(:), f_idft(:), '.');
axis equal

%% draw surface
figure(2);
clf;
surf(x1m, x2m, f);
hold on;
plot3(x_interp(:,1), x_interp(:,2), f_interp, 'ko');
plot3(x_interp(:,1), x_interp(:,2), f_idft, 'r.');
