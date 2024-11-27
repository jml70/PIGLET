%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% test Laplacian operator

n_grid  = [1 1 1]*32;
domain  = [1 2 3]*pi;

%% define grid
x1          = (1:n_grid(1))/(n_grid(1)+1)*domain(1);
x2          = (1:n_grid(2))/(n_grid(2)+1)*domain(2);
x3          = (1:n_grid(3))/(n_grid(3)+1)*domain(3);
dx1         = mean(diff(x1));
dx2         = mean(diff(x2));
dx3         = mean(diff(x3));
dx          = [dx1 dx2 dx3];
[x1m,x2m,x3m]=ndgrid(x1,x2,x3);

%% define test function on grid
f           = sin(x1m) .* sin(x2m) .* sin(x3m);
del_f_ref   = -3*f(2:end-1,2:end-1,2:end-1);

%% evaluate 
[D,BC]      = laplace_operator_o2(n_grid, dx);
del_f       = reshape(D*f(:), n_grid-2);
del_f_err   = del_f - del_f_ref;

%% solve subject to boundary condition
tic;
f_sol       = [D;BC] \ [del_f(:); BC*f(:)];
f_sol       = reshape(f_sol, n_grid);
fprintf('solution took %g s\n', toc);
f_err       = f_sol - f;
fprintf('error in solution: %g\n', norm(f_err,'fro'));

%% compare
figure(1);
clf;
plot(del_f(:), del_f_ref(:), '.')
fprintf('error: %g\n', rms(del_f_err(:)))