%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% test interpolation of derivative 

n_grid = [64 64 64];
domain = [1 1 1];
n_interp=100;

%% define grid
x1          = linspace(0, domain(1), n_grid(1));
x2          = linspace(0, domain(2), n_grid(2));
x3          = linspace(0, domain(3), n_grid(3));

%% evaluate test function on grid
[x1m,x2m,x3m]=ndgrid(x1,x2,x3);
f           = (x1m.^2 + x2m.^2 + x3m.^2)/2;

%% evaluate test points
% select a set of points away from the edges
domain_cut  = [x1(end-1)-x1(2), x2(end-1)-x2(2), x3(end-1)-x3(2)];
xi          = diag(domain_cut) * rand(3,n_interp) + [x1(2); x2(2); x3(2)];
fx_ref      = xi(1,:);
fy_ref      = xi(2,:);
fz_ref      = xi(3,:);
f_ref       = sum(xi.^2,1)/2;
delf_ref    = 3*ones(1,n_interp);

%% evaluate gradient
[Dx,Dy,Dz,C]= grad_operator_M1Q4(x1, x2, x3, xi);
fx_interp   = Dx*f(:);
fy_interp   = Dy*f(:);
fz_interp   = Dz*f(:);
f_interp    = C*f(:);

%% evaluate laplacian
D           = del_operator_M1Q4(x1, x2, x3, xi);
delf_interp = D*f(:);

%% evaluate error
f_error     = f_ref(:) - f_interp(:);
fx_error    = fx_ref(:) - fx_interp(:);
fy_error    = fy_ref(:) - fy_interp(:);
fz_error    = fz_ref(:) - fz_interp(:);
delf_error  = delf_ref(:)-delf_interp(:);

fprintf('error in    f(x): %g\n', norm(f_error));
fprintf('error in   fx(x): %g\n', norm(fx_error));
fprintf('error in   fy(x): %g\n', norm(fy_error));
fprintf('error in   fz(x): %g\n', norm(fz_error));
fprintf('error in delf(x): %g\n', norm(delf_error));

%% plot
figure(1);
clf;
plot(fx_ref, fx_interp, '.');
hold on;
plot(fy_ref, fy_interp, '+');
plot(fz_ref, fz_interp, 'x');
plot(f_ref, f_interp, 'o');