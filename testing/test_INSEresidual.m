%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% test evaluation of the residual in incompressible Navier Stokes equation
addpath([pwd '/../']);
makepath;

%% input parameters
n_grid  = [10 10 10];
domain  = [1 1 1]*pi/8;
n_pts   = 100; % number of sample points
n_interior=prod(n_grid);% number of interior grid points
nu      = 1;
gamma   = 10;% physics loss weight

%% define grid
x1      = linspace(0, domain(1), n_grid(1));
x2      = linspace(0, domain(2), n_grid(2));
x3      = linspace(0, domain(3), n_grid(3));
[x1m,x2m,x3m] = ndgrid(x1,x2,x3);
dx1     = mean(diff(x1));
dx2     = mean(diff(x2));
dx3     = mean(diff(x3));

%% define random sample of points
domain_cut  = [x1(end-1)-x1(2), x2(end-1)-x2(2), x3(end-1)-x3(2)];
pos         = diag(domain_cut) * rand(3,n_pts) + [x1(2); x2(2); x3(2)];
%pos     = diag(domain) * rand(3, n_pts);

%% define mean velocity field
% uniform velocity gradient
vgt     = randn(3,3);
Q_ref   =-trace(vgt^2);

% velocity field is linear u = vgt * x
vgt     = reshape(vgt, [1 1 1 3 3]);
u_mean  = vgt(1,1,1,:,1).*x1m + vgt(1,1,1,:,2).*x2m + vgt(1,1,1,:,3).*x3m;
vgt     = squeeze(vgt);
u_std   = inf(size(u_mean));

% corresponding pressure field is quadratic 
p_ref   = (x1m.^2+x2m.^2+x3m.^2) * (Q_ref/6);
[DEL,BC]= laplace_operator_o2(n_grid, [dx1 dx2 dx3]);
p_BC    = BC * p_ref(:);
n_BC    = length(p_BC);

% corresponding acceleration due to pressure gradient
vel     = vgt*pos;
acc     = -pos * Q_ref/3;
rand_acc= randn(3,n_pts);

%% evaluate residual for only acceleration part
[f_acc, gradf_acc] = INSEresidual(x1, x2, x3, u_mean, u_std, 0*u_mean, p_BC, pos, vel, acc, 0, gamma);
fprintf('error in pressure gradient: %g\n', f_acc);

%% evaluate gradient of residual for zero velocity and varying pressure boundary
fprintf('evaluating gradient with respect to pressure boundary:\n');
u_zero  = zeros(size(u_mean));
p_zero  = p_BC;%zeros(size(p_BC));
[f0, gradf_acc] = INSEresidual(x1, x2, x3, u_zero, u_std, u_zero, p_zero, pos, vel, acc, 0, gamma);
gradf_BC =gradf_acc(end-n_BC+1:end);

% find gradient of solution directly
dp = 1e-5;
tic;
delta_f   = zeros(n_BC,1);
for i = 1 : n_BC
    delta_p     = p_zero;
    delta_p(i)  = delta_p(i) + dp;
    delta_f(i)  = INSEresidual(x1, x2, x3, u_zero, u_std, u_zero, delta_p, pos, vel, acc, 0, gamma);
end
gradf_fd_BC  = (delta_f-f0)/dp;
gradf_err_BC = gradf_fd_BC - gradf_BC;
toc;
fprintf('absolute error in gradient: %g\n', norm(gradf_err_BC));
fprintf('relative error in gradient: %.3f%%\n', 100*norm(gradf_err_BC)/norm(gradf_fd_BC));

%% check velocity gradient
% pressure boundary = 0, find variation with velocity
[f0, gradf_acc] = INSEresidual(x1, x2, x3, u_mean, u_std, u_zero, p_BC, pos, vel, rand_acc, nu, gamma);
gradf_u = gradf_acc(1:3*n_interior);
fprintf('evaluating gradient with respect to velocity:\n');
du          = 1e-8;
tic;
for i = 1 : 3*n_interior
    delta_u    = u_zero;
    delta_u(i) = delta_u(i) + du;
    delta_f(i) = INSEresidual(x1, x2, x3, u_mean, u_std, delta_u, p_BC, pos, vel, rand_acc, nu, gamma);
end
toc;
gradf_fd_u  = (delta_f-f0)/du;
gradf_err_u = gradf_fd_u - gradf_u;

fprintf('absolute error in gradient: %g\n', norm(gradf_err_u));
fprintf('relative error in gradient: %.3f%%\n', 100*norm(gradf_err_u)/norm(gradf_fd_u));

%% plot
figure(1);
clf;
subplot(1,2,1);
plot(gradf_fd_u, gradf_u, '.');
subplot(1,2,2);
plot(gradf_fd_BC, gradf_BC, '.');