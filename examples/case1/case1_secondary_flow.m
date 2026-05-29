%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% create a model for the secondary flow inside square duct
% 
% following 
% Pirozzoli S, Modesti D, Orlandi P, Grasso F. Turbulence and secondary motions in square duct flow. Journal of Fluid Mechanics. 2018;840:631-655. doi:10.1017/jfm.2018.66
%
% the secondary motions are the solution to eigenvalue problem
%
%   del(phi) = -k^2 * phi
% 
% where phi(y,z) is the streamfunction
% on the domain [-1,1] x [-1, 1]
% 
% this has general solutions like
%   phi(y,z) = A * sin(ny*pi*(y+1)/2) * sin(nz*pi*(z+1)/2)
% for the case k = 49.373, there are two ways to form this
%   ny = 4, nz = 2
%   ny = 2, nz = 4
% which means the solution is the form
%   phi(y,z) = A * sin(4*pi*(y/h+1)/2) * sin(2*pi*(z/h+1)/2)
%            + B * sin(2*pi*(y/h+1)/2) * sin(4*pi*(z/h+1)/2)
% where A and B are constants. The paper uses A = -1 and B = 1;
%
% the mean flow is specified by the vorticity
%   del(phi) = -omega = dv/dz - dw/dz


%% input parameters
h       = 0.1;
n_grid  = 128;

%% define grid
y       = linspace(-h, h, n_grid);
z       = linspace(-h, h, n_grid);
[ym,zm] = ndgrid(y,z);
dx      = mean(diff(y));

%% define solution
k       = pi/2 * sqrt(2^2 + 4^2);
phi     = sin(4*pi*(ym/h+1)/2) .* sin(2*pi*(zm/h+1)/2) ...
        - sin(2*pi*(ym/h+1)/2) .* sin(4*pi*(zm/h+1)/2);
v       =-2*pi/(2*h) * sin(4*pi*(ym/h+1)/2) .* cos(2*pi*(zm/h+1)/2) ...
        + 4*pi/(2*h) * sin(2*pi*(ym/h+1)/2) .* cos(4*pi*(zm/h+1)/2);
w       = 4*pi/(2*h) * cos(4*pi*(ym/h+1)/2) .* sin(2*pi*(zm/h+1)/2) ...
        - 2*pi/(2*h) * cos(2*pi*(ym/h+1)/2) .* sin(4*pi*(zm/h+1)/2);

del_phi     = 4*del2(phi, dx, dx);
[dvdz,dvdy] = gradient(v, dx, dx);
[dwdz,dwdy] = gradient(w, dx, dx);
omega       = dvdz - dwdy;

%% show
figure(1);
clf;
clevel = 11;
scale = 2;
ry = 1 : 2 : n_grid;
rz = 1 : 2 : n_grid;
contourf(1+ym/h, 1+zm/h, phi, clevel);
hold on
quiver(1+ym(ry,rz)/h, 1+zm(ry,rz)/h, v(ry,rz), w(ry,rz), scale, 'k');
axis equal xy;
xlim([-1 1]+1);
ylim([-1 1]+1);

%% check solution
figure(2);
clf;

nexttile;
plot(phi(:), del_phi(:), '.');
hold on;
plot([-1 1], -[-1 1]*(k^2/h^2), 'k-', 'linewidth', 2);
axis square;
xlabel('$\Phi$','Interpreter','latex')
ylabel('$\nabla^2\Phi$','Interpreter','latex')
set(gca,'ticklabelinterpreter','latex','fontsize',font_size);

nexttile;
plot(del_phi(:), -omega(:), '.');
hold on;
plot([-1 1]*8000, [-1 1]*8000, 'k-')
axis square;
xlabel('$\nabla^2\Phi$','Interpreter','latex')
ylabel('$-\omega_x$','Interpreter','latex')
