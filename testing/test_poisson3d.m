%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% test poisson3d solver
%
% generate a random scalar field on a Cartesian grid
% evaluate the Laplacian using a second order stencil
% solve the inverse problem using poisson3d 

%% input parameters
n_grid  = [33 32 65];
domain  = [1 2 3];

%% define grid
x1      = linspace(0, domain(1), n_grid(1));
x2      = linspace(0, domain(2), n_grid(2));
x3      = linspace(0, domain(3), n_grid(3));
[x1m,x2m,x3m]=ndgrid(x1, x2, x3);
dx1     = mean(diff(x1));
dx2     = mean(diff(x2));
dx3     = mean(diff(x3));

%% define test function and source term
%p_ref   = x1m.^2 + x2m.^2 + x3m.^2;
p_ref   = randn(n_grid);                % random pressure field
Q       = del2(p_ref, dx2, dx1, dx3)*6; % Laplacian of pressure field
% combine source term with boundary condition
PandQ   = p_ref;
PandQ(2:end-1,2:end-1,2:end-1) = Q(2:end-1,2:end-1,2:end-1);

%% solve
tic;
p_sol   = poisson3d(PandQ, dx1, dx2, dx3);
toc;

%% evaluate residual
interior= true(n_grid);
interior([1 end],:,:) = false;
interior(:,[1 end],:) = false;
interior(:,:,[1 end]) = false;
p_err   = p_sol - p_ref;
maxerr  = norm(p_err(:), 'inf');
rmserr  = rms(p_err(:));
fprintf('max error: %g\n', maxerr);
fprintf('rms error: %g\n', rmserr);
