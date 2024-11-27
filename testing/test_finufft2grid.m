%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% test evaluating nonuniform DFT using nufft3grid
cd('..'); makepath; cd('testing');

%% inpt parameters
n_pts   = 50;
n_grid  = [128 129];
domain  = [2 pi];
n_trans = 10;

%% generate input data
% randomly distribuflipted points on domain
x       = rand(n_pts, 2) * diag(domain);
f       = randn(n_pts, n_trans);

%% evaluate transform with nufft3grid
fprintf('finufft2grid:\n');
tic;
[f_dft, kx, ky] = finufft2grid(f, x, n_grid, domain);
toc;

%% evaluate with nufftn
fprintf('nufftn:\n');
[kxmat,kymat] = ndgrid(kx, ky);
kmat    = [kxmat(:) kymat(:)];

tic;
f_ref = zeros(size(kmat,1), n_trans);
for t = 1 : n_trans
    f_ref(:,t) = nufftn(f(:,t), x, kmat/(2*pi));
end
toc;
f_ref = reshape(f_ref, size(f_dft));

%% inverse transform
f_err       = f_ref - f_dft;
abs_error   = norm(f_ref(:) - f_dft(:), 'fro');
typ_error   = rms(abs(f_ref(:)-f_dft(:)));
fprintf('error in f^ = %g\n', abs_error);
fprintf('typical error=%g\n', typ_error);


