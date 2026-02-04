%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% test evaluating nonuniform DFT using nufft3grid
addpath([pwd '/../cmcl-nufft/matlab']);
n_pts   = 10e3;
n_grid  = [128 128 128];
domain  = [2 2*pi/6 2*pi/12];

%% generate input data
% randomly distributed points on domain
x       = -rand(n_pts, 3) * diag(domain)*2;
f       = randn(n_pts, 1);

%% evaluate transform with nufft3grid
fprintf('nufft3grid:\n');
tic;
[f_dft, kx, ky, kz] = nufft3grid(f, x, n_grid, domain);
toc;

%% evaluate with nufftn
fprintf('nufftn:\n');
[kxmat,kymat,kzmat] = ndgrid(kx, ky, kz);
kmat    = [kxmat(:) kymat(:) kzmat(:)];

tic;
f_ref = nufftn(f, x, kmat/(2*pi));
toc;
f_ref = reshape(f_ref, size(f_dft));

%% evaluate residual
f_err       = f_ref - f_dft;
abs_error   = norm(f_ref(:) - f_dft(:), 2)

figure(1);
clf;
%imagesc(squeeze(abs(f_err(:,:,1))<1));
colorbar;
plot(real(f_ref(:)), real(f_dft(:)), '.')
hold on;
plot(imag(f_ref(:)), imag(f_dft(:)), '.')

