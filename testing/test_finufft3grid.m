%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% test evaluating nonuniform DFT using finufft3grid

n_grid  = [128 192 192];
n_pts   = 2e5;
domain  = [1 2 3];
n_trans = 3; % number of transforms
precision='double';

%% generate input data
% randomly distributed points on domain
x       = -rand(n_pts, 3) * diag(domain)*2;
f       = randn(n_pts, n_trans);

% cast to required precision
x       = cast(x, precision);
f       = cast(f, precision);

%% evaluate transform with nufft3grid
fprintf('finufft3grid:\n');
tic;
[f_dft, kx, ky, kz] = finufft3grid(f, x, n_grid, domain);
toc;

%% evaluate with nufftn
fprintf('nufftn:\n');
[kxmat,kymat,kzmat] = ndgrid(kx, ky, kz);
kmat    = [kxmat(:) kymat(:) kzmat(:)];

tic;
f_ref   = zeros([n_grid n_trans]);
for t = 1 : n_trans
    %f_ref(:,:,:,t) = reshape(nufftn(f(:,t), x, kmat/(2*pi)), n_grid);
end
toc;
f_ref = reshape(f_ref, size(f_dft));

%% evaluate residual
f_err       = f_ref - f_dft;
abs_error   = norm(f_err, 'fro');
fprintf('|f - f_ref|: %g\n', abs_error);
fprintf('|f_ref|    : %g\n', norm(f_ref,'fro'));
return;
%% compare components
figure(1);
clf;
%imagesc(squeeze(abs(f_err(:,:,1))<1));
colorbar;
plot(real(f_ref(:)), real(f_dft(:)), '.')
hold on;
plot(imag(f_ref(:)), imag(f_dft(:)), '.')

