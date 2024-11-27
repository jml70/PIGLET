%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% test interpolation of periodic data using nonuniform inverse Fourier
% transform nuift2grid

%% input
N       = [65 33];
ksize   = [7 7];
sigma   = 3;
domain  = [2.8 3.6];
n_pts   = 1e4;
n_trans = 10; % number of separate inverse transforms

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
f       = sin(k1vec(3) .* x1vec(:)) .* cos(k2vec(3).*x2vec);

f_pad   = padarray(f,N,'circular','both');
x1pad   = [x1vec-domain(1), x1vec, x1vec+domain(1)];
x2pad   = [x2vec-domain(2), x2vec, x2vec+domain(2)];

tic;

f_interp= interpn(x1pad, x2pad, f_pad, x_interp(:,1), x_interp(:,2), 'spline');
t_spline= toc;
fprintf('spline took %0.3f seconds\n', t_spline);

%% evaluate DFT and IDFT
DFT     = fft2(f);
DFT_nd  = repmat(DFT,[1 1 n_trans]);
tic;
f_idft  = finuift2grid(k1vec, k2vec, DFT_nd, x_interp);
t_idft  = toc;
fprintf('nuift2 took %0.3f seconds\n', t_idft);

f_idft  = real(f_idft(:,1));

%% report discrepancy
f_error = f_idft - f_interp;
f_RMS   = rms(f_interp);
f_RMSE  = rms(f_error);
SNR     = (f_RMS/f_RMSE)^2;
SNR_dB  = 10*log10(SNR);
fprintf('RMS residual: %g\n', f_RMSE);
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
