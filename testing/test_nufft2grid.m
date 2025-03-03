%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% test evaluating nonuniform DFT using nufft3grid
cd('..'); makepath; cd('testing');

%% inpt parameters
n_pts   = 1000;
n_grid  = [65 33];
domain  = [2 pi];
tol     = 1e-13;
useMATLAB=false;

%% generate input data
% randomly distribuflipted points on domain
%x       = rand(n_pts, 2) * diag(domain);
%f       = randn(n_pts, 1);
x1      = (1:n_grid(1))/n_grid(1)*domain(1);
x2      = (1:n_grid(2))/n_grid(2)*domain(2);
n_pts   = prod(n_grid);
[x1m,x2m]=ndgrid(x1,x2);
x       = [x1m(:) x2m(:)];
penny;
f       = randn(n_grid);

f_uniform=fft2(f);

%% evaluate transform with nufft3grid
fprintf('nufft2grid:\n');
tic;
[f_dft, kx, ky] = nufft2grid(f(:), x, n_grid, domain, tol, useMATLAB);
toc;

%% evaluate with nufftn
fprintf('nufftn:\n');
[kxmat,kymat] = ndgrid(kx, ky);
kmat    = [kxmat(:) kymat(:)];

tic;
f_ref = nufftn(f(:), x, kmat/(2*pi));
toc;
f_ref = reshape(f_ref, size(kxmat));

%% inverse transform
f_ift       = ifftn(f_dft);
f_ift       = circshift(f_ift,-[1 1]);
f_err       = f_ref - f_dft;
abs_error   = norm(f_ref(:) - f_dft(:), 2);
typ_error   = rms(abs(f_ref(:)-f_dft(:)));
fprintf('imag ifft(f^) = %g\n', norm(imag(f_ift)));
fprintf('real ifft(f^) = %g\n', norm(real(f_ift)));
fprintf('error in f^ = %g\n', abs_error);
fprintf('typical error=%g\n', typ_error);
fprintf('error in ifft = %g\n', norm(f - f_ift));

%% evaluate residual
figure(1);
clf;
subplot(1,2,1);
imagesc(real(f_ift-f));
colorbar;
axis equal tight;

subplot(1,2,2);
imagesc(real(f_ift));
axis equal tight;
colormap redblue;
colorbar;


