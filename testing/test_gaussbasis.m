%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%
N  = 33;
x0 = [0;0];
k0 = 2*pi;

%% define grid
x1vec   = linspace(-1,1,N);
x2vec   = linspace(-1,1,N);
x3vec   = linspace(-1,1,N);
dx      = mean(diff(x1vec));
h       = 1;

[x1m,x2m,x3m] = ndgrid(x1vec,x2vec,x3vec);
xmat    = [x1m(:) x2m(:) x3m(:)]';

%% evaluate basis function
basis   = gaussbasis(xmat, x0, k0, h);
basis   = reshape(basis, [N N N 3]);

alpha   = [1i*k0 1i*k0 -pi];

u_x     = basis .* reshape(alpha,[1 1 1 3]);
u_x     = real(u_x);

div_u   = divn(u_x, dx, dx, dx);

%% plot in 3D
figure(1);
clf;
hold on;
slicen(x1vec, x2vec, x3vec, div_u, [-8*dx 0 8*dx], 0, 0);
quiver3(x1m, x2m, x3m, u_x(:,:,:,1), u_x(:,:,:,2), u_x(:,:,:,3), 'k-');
colorbar;
zlabel('z');
axis equal tight xy;
view(3);
