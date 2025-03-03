%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% test the objective function for fitting a transfer function

%% inputs
M       = 1;
P       = 11;
Q       = 33;
n_trials= 1000;

sigma   = [2.0 2.0];
domain  = [pi 2*pi];

%% define mask
mask_x2 = (1:P)' < P/2+1;
mask_x3 = (1:Q)  < Q/2+1;
mask    = mask_x2 .* mask_x3;
mask    = shiftdim(mask,-1);

rho_phys= imfilter(mask, mask, 'circular', 'same');
rho_phys= ifftshift(rho_phys);

%% define autocorrelation function
Rx      = fspecial('gaussian', [P 1], sigma(1));
Ry      = fspecial('gaussian', [1 Q], sigma(2));

Rx_four = fft(ifftshift(Rx));
Ry_four = fft(ifftshift(Ry));
R_four  = Rx_four .* Ry_four;
R_phys  = ifftn(R_four,'symmetric');
R_phys  = fftshift(R_phys);

% define transfer function
G_four  = (randn(M,M,P,Q) + 1i*randn(M,M,P,Q))*0.1 + eye(M);
p_prime = [1 P:-1:2];
q_prime = [1 Q:-1:2];
G_four  = 1/2*(G_four + G_four(:,:,p_prime,q_prime));

%% generate random process
x2      = (0:P-1)/P * domain(1);
x3      = (0:Q-1)/Q * domain(2);

Ruu_four= zeros(M,M,P,Q);
Yuu_four= zeros(M,M,P,Q);
Ruv_four= zeros(M,M,P,Q);
Yuv_four= zeros(M,M,P,Q);

for n = 1 : n_trials
    %% generate random field
    u   = randn(M,P,Q);
    U   = fft(fft(u,[],3),[],2);
    U   = U .* shiftdim(R_four,-1);
    u   = ifft(ifft(u,[],3),[],2,'symmetric');

    %% generate correlated signal with additive noise
    U   = reshape(U, [M 1 P Q]);
    V   = pagemtimes(G_four, U);
    v   = ifft(ifft(V,[],4),[],3,'symmetric');
    v   = reshape(v, [M P Q]);

    %% mask
    umask   = u .* mask;
    vmask   = v .* mask;
    
    % Ft of masked signal
    Umask   = fft(fft(umask,[],3),[],2);
    Vmask   = fft(fft(vmask,[],3),[],2);
    % permute to convenient ordering
    Umask   = reshape(Umask, [M 1 P Q]);
    Vmask   = reshape(Vmask, [M 1 P Q]);

    %% add to correlation
    Ruu_four= Ruu_four + permute(U, [2 1 3 4]) .* conj(U) / n_trials;
    Ruv_four= Ruv_four + permute(V, [2 1 3 4]) .* conj(U) / n_trials;
    Yuu_four= Yuu_four + permute(Umask,[2 1 3 4]).*conj(Umask) / n_trials;
    Yuv_four= Yuv_four + permute(Vmask,[2 1 3 4]).*conj(Umask) / n_trials;
end

%% inverse transform
Ruu_phys    = ifft(ifft(Ruu_four,[],4),[],3,'symmetric');
Ruv_phys    = ifft(ifft(Ruv_four,[],4),[],3,'symmetric');
Yuu_phys    = ifft(ifft(Yuu_four,[],4),[],3,'symmetric');
Yuv_phys    = ifft(ifft(Yuv_four,[],4),[],3,'symmetric');

%% plot
figure(1);
clf;

Ruu_0 = squeeze(Ruu_phys(1,1,:,:));

nexttile;
surf(fftshift(Ruu_0),'FaceColor','none');
axis equal tight xy;
colorbar;

%nexttile;
hold on;
surf(R_phys*P*Q/2,'FaceColor','none','EdgeColor','r');
axis equal tight xy;
colorbar;
