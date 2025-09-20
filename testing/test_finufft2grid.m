%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% test evaluating nonuniform DFT using nufft3grid
cd('..'); makepath; cd('testing');

%% inpt parameters
n_pts   = 1e3;
n_grid  = [64 32];
domain  = [2 pi];
n_trans = 201;
n_repeat = 10;
useGPU   = false;
setenv('OMP_NUM_THREADS','8');

%% generate input data
% randomly distribuflipted points on domain
x       = rand(n_pts, 2) * diag(domain);
f       = randn(n_pts, n_trans);

%% evaluate transform with nufft3grid
fprintf('nufft2grid:      ');
[f_dft, kx, ky] = nufft2grid(f(:,1), x, n_grid, domain);
tic;
for n=1:n_repeat
    f_dft=zeros([n_grid n_trans]);
    for t = 1 : n_trans
        [f_dft(:,:,t), kx, ky] = nufft2grid(f(:,t), x, n_grid, domain);
    end
end
t_cmcl = toc;
fprintf('%0.3f ms / eval\n', 1e3*t_cmcl/n_repeat);

%% evaluate transform with nufft3grid
fprintf('finufft2grid:    ');
tic;
for n=1:n_repeat
    [f_dft, kx, ky] = finufft2grid(f, x, n_grid, domain, 'UseGPU', useGPU);
end
t_flatiron = toc;
fprintf('%0.3f ms / eval\n', 1e3*t_flatiron/n_repeat);
fprintf('speedup = %0.2f x\n', t_cmcl/t_flatiron);

%% evaluate with nufftn
fprintf('nufftn:          ');
[kxmat,kymat] = ndgrid(kx, ky);
kmat    = [kxmat(:) kymat(:)];

tic;
f_ref = zeros(size(kmat,1), n_trans);
for t = 1 : n_trans
    f_ref(:,t) = nufftn(f(:,t), x, kmat/(2*pi));
end
t_matlab = toc;
f_ref = reshape(f_ref, size(f_dft));
fprintf('%0.3f ms / eval\n', 1e3*t_matlab);

%% inverse transform
f_err       = f_ref - f_dft;
abs_error   = norm(f_ref(:) - f_dft(:), 'fro');
typ_error   = rms(abs(f_ref(:)-f_dft(:)));
fprintf('error in f^ = %g\n', abs_error);
fprintf('typical error=%g\n', typ_error);
