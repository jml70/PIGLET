%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% test nonuniform DFT applied to random data
addpath([pwd '/../cmcl-nufft/matlab/']);
n_pts   = 1e4;
n_kappa = [128 65 33];
domain  = [2 2*pi/6 2*pi/12];

%% generate random data
% random spatial data
x       = rand(n_pts,1)*domain(1);
y       = rand(n_pts,1)*domain(2);
z       = rand(n_pts,1)*domain(3);
f       = randn(n_pts,1);
% wavenumber query points
k1vec   = [0:floor(n_kappa(1)/2), -ceil(n_kappa(1)/2)+1:-1] * 2*pi/domain(1);
k2vec   = [0:floor(n_kappa(2)/2), -ceil(n_kappa(2)/2)+1:-1] * 2*pi/domain(2);
k3vec   = [0:floor(n_kappa(3)/2), -ceil(n_kappa(3)/2)+1:-1] * 2*pi/domain(3);
[k1,k2,k3]=ndgrid(k1vec, k2vec, k3vec);
k3mat    = [k1(:) k2(:) k3(:)];
[k1,k2] = ndgrid(k1vec, k2vec);
k2mat    = [k1(:) k2(:)];

%% evaluate using matlab
fprintf('MATLAB 2D:\n');
tic;
F2_mat   = nufftn(f, [x y], k2mat/(2*pi));
toc;
fprintf('MATLAB 3D:\n');
tic;
F3_mat   = nufftn(f, [x y z], k3mat/(2*pi));
toc;

%% evaluate using CMCL nufft
fprintf('CMCL 2D:\n');
tic;
%F2_cmcl  = nufft2d3(n_pts, x, y, f, -1, eps, n_kappa(1)*n_kappa(2), k2mat(:,1), k2mat(:,2));
F2_cmcl  = nufft2(f, [x y], k2mat/(2*pi));
toc;

fprintf('CMCL 3D:\n');
tic;
%F_cmcl  = nufft3d3(n_pts, x, y, z, f, -1, eps, prod(n_kappa), k3mat(:,1), k3mat(:,2), k3mat(:,3));
F3_cmcl  = nufft3(f, [x y z], k3mat/(2*pi));
toc;

%% difference
fprintf('2D error:\n')
abs_error = norm(F2_mat - F2_cmcl, 2)
rel_error = abs_error / norm(F2_mat,2)

fprintf('3D error:\n')
abs_error = norm(F3_mat - F3_cmcl, 2)
rel_error = abs_error / norm(F3_mat,2)