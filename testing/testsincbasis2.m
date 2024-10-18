%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% 
n_basis     = 9;
n_r         = 34;
r           = (rand(1,n_r));%linspace(0, 1, n_r);
dr          = diff(r(1:2));
kappa       = (0 : n_basis-1)/n_r * pi/dr;

[x1m,x2m]   = ndgrid(r, r);
B0_r        = sincbasis(x1m-x2m, kappa);
B1_r        = sincbasis(x1m-x2m, kappa, 1);

C0_r        = 1/2*(B0_r + cos((x1m(:)-x2m(:)).*kappa));
C1_r        = 1/2*(B1_r - sin((x1m(:)-x2m(:)).*kappa).*kappa);

r12         = x1m-x2m;
D0_r        = cos(r12(:).*kappa);
D1_r        =-sin(r12(:).*kappa).*kappa;

%% reshape
B0_r        = reshape(B0_r, n_r, n_r, n_basis);
B1_r        = reshape(B1_r, n_r, n_r, n_basis);
C0_r        = reshape(C0_r, n_r, n_r, n_basis);
C1_r        = reshape(C1_r, n_r, n_r, n_basis);
D0_r        = reshape(D0_r, n_r, n_r, n_basis);
D1_r        = reshape(D1_r, n_r, n_r, n_basis);
%D0_r        = C1_r + 1/2*B1_r;

%% compare eigendecomposition
figure(1);
clf;
tiledlayout(2,5);
for i = 1:n_basis
    [Q,D0] = eig(D0_r(:,:,i));
    D1 = Q'* D1_r(:,:,i) * Q;

    nexttile;
    imagesc(log(abs(D1)));
    title(sprintf('$\\kappa=%d$',kappa(i)),'interpreter','latex');
    axis equal tight;
    colorbar;
end

