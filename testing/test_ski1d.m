% unit test for ski1d
% generate a random autocorrelation sequence 
% and compare the result of ski1d with the exact covariance matrix

N   = 33; % number of grid points
ell = 0.2; % length scale of autocorrelation
P   = 100;
Q   = 200;
n_ensemble = 1;

%% create set of points
x    = (0:N-1)/N; % grid points
xpad = [x, 1];
xP   = sort(rand(1,P));
xQ   = sort(rand(1,Q));
dx   = mean(diff(x));

%% create an ensemble using linear interpolation
G    = fspecial('gaussian', [N 1], ell/dx);
R    = zeros(N,1);
K_xx = zeros(N,N);
K_pq = zeros(P, Q);
dx  = mean(diff(x)); % spacing between grid points

for n = 1 : n_ensemble
    % random vector
    u0= randn(N,1);
    % convolve with kernel
    u0= cconv(u0, G, N);
    % interpolate at different shifts
    for shift = 0 : N-1
        u = circshift(u0, shift, 1);
        uP= interp1(xpad, [u;u(1)], xP, 'linear');
        uQ= interp1(xpad, [u;u(1)], xQ, 'linear');

        K_pq = K_pq + uP(:) .* uQ / (N * n_ensemble);
        K_xx = K_xx  + u*u' / (N*n_ensemble);
    end
    % save autocorrelation function
    U  = fft(u0);
    R0 = ifft(abs(U).^2, 'symmetric')/N;
    R  = R + R0 / n_ensemble;
end

%% compute covariance using ski1d
K_ski=ski1d(x, R, xP, xQ);

%% compare results
err = norm(K_pq - K_ski,2) / norm(K_pq,2);
fprintf('relative error between exact and ski1d covariance: %e\n', err);

%% plot autocorrelation function
figure(1);
clf;
plot(x, R, 'o-');

%% compare results graphically
figure(2);
clf;
tiledlayout(2,2);

nexttile;
imagesc(K_pq);
axis equal tight;
colorbar;
title('Reference');

nexttile;
imagesc(K_ski);
axis equal tight;
colorbar;
title('Structured kernel interpolation')

nexttile;
imagesc(K_ski-K_pq);
axis equal tight;
colorbar;
title('Error in structured kernel interpolation')