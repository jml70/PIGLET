%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% test poisson3d adjoint
%
% generate a random scalar pressure field on a Cartesian grid
% generate another random field for the adjoint
% 

%% input parameters
n_grid  = [16 16 16];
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
f       = randn(n_grid);                % random adjoint
% f([1 end],:,:)=0;
% f(:,[1 end],:)=0;
% f(:,:,[1 end])=0;

%% find adjoint
tic;
dGdQ    = poisson3d_adjoint(f, dx1, dx2, dx3);
toc;
tic;
dGdQ_ref= zeros(n_grid);
for i = 1 : prod(n_grid)
   dQ   = zeros(n_grid);
   dQ(i)= 1;
   p    = poisson3d(dQ, dx1, dx2, dx3);
   dGdQ_ref(i) = sum(p.*f, 'all');
end
toc;

%% evaluate residual
interior= true(n_grid);
interior([1 end],:,:) = false;
interior(:,[1 end],:) = false;
interior(:,:,[1 end]) = false;
dGdQ_err   = dGdQ - dGdQ_ref;
maxerr  = norm(dGdQ_err(:), 'inf');
rmserr  = rms(dGdQ_err(:));
fprintf('max error: %g\n', maxerr);
fprintf('rms error: %g\n', rmserr);

%% plot
figure(1);
clf;
plot(dGdQ_ref( interior), dGdQ( interior), '.');
hold on;
plot(dGdQ_ref(~interior), dGdQ(~interior), '.');
%plot([-4 4], [-4 4], 'k-');
%plot([-4 4], [-4 4]*2, 'r-');
