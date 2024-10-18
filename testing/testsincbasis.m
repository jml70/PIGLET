%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% 
n_r         = 50;
r           = linspace(0, 1, n_r);
dr          = diff(r(1:2));
kappa       = (0 : n_r)/n_r * pi/dr;
n_basis     = length(kappa);

[x1m,x2m]   = ndgrid(r, r);
tic;
B0_r        = sincbasis(x1m-x2m, kappa);
B1_r        = 1/2*sin((x1m(:)-x2m(:)).* kappa);

C0_r        = 1/2*(B0_r + cos((x1m(:)-x2m(:)).*kappa));
C1_r        = 1/2*(B1_r - sin((x1m(:)-x2m(:)).*kappa).*kappa);
toc;

D0_r        = 1/2*sinebasis((x1m-x2m)/2, kappa) .* sincbasis((x1m-x2m)/2, kappa) ...
            + 1/2*sinebasis((x1m-x2m), kappa);
%qfun        = @(r,k)(1.0./r.^2.*(sin(k.*r).*2.0+k.^2.*r.^2.*sin(k.*r)-k.*r.*cos(k.*r).*2.0).*(-1.0./2.0))./k;
%D0_r        = qfun(x1m(:)-x2m(:), kappa);
%D0_r(x1m==x2m,:)=0;
%D0_r(:,kappa==0)=0;
%basis       = sincbasis(r, kappa);
basis       = 1/2*(sincbasis(r,kappa) + cos(r(:).*kappa));

%% construct a random correlation matrix
n_trials    = 1e3;
fprintf('searching for a counter-example:\n');
for t = 1 : n_trials
    %%
    alphaU      = rand(n_basis,1);
    alphaW      = rand(n_basis,1);
    Ruu         = reshape(C0_r * alphaU, [n_r n_r]);
    Rww         = reshape(C0_r * alphaW, [n_r n_r]);
    alphaUW     = 1*sqrt(alphaU .* alphaW);
    alphaUW(1)  = 0;
    Ruw         = reshape(D0_r * alphaUW, [n_r n_r]);
    
    Z           = zeros(n_r);
    EE          = {Ruu, Z, Z, Ruw; 
                   Z, Ruu, Ruw, Z; 
                   Z, -Ruw, Rww, Z;
                   -Ruw, Z, Z, Rww};
    EE          = cell2mat(EE);
    mineig      = min(eig(EE));
    %%
    if mineig < 0
        break;
    end
end
fprintf('min eig: %g\n', min(eig(EE)));


%%
mineig      = zeros(1,n_basis);
figure(1);
clf;

for b = 1 : n_basis
    K           = reshape(B0_r(:,b), [n_r n_r]);
    lam         = eig(K);
    mineig(b)   = min(lam);
    plot(lam);
    hold on;
end
plot(mineig, 'k-');

%% plot kernel
figure(2);
b=2;
K           = reshape(D0_r(:,b), [n_r n_r]);
imagesc(r,r,K);
axis equal tight xy;
colorbar;

%% plot basis
figure(3);
plot(basis);
