%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% 

n_r         = 50;
r           = linspace(0, 1, n_r);
dr          = diff(r(1:2));
sigma       = r(2:end);
n_basis     = n_r-1;

[x1m,x2m]   = ndgrid(r, r);
B0_r        = rbfbasis(x1m-x2m, sigma);
basis       = rbfbasis(r(2:end), sigma);

%%
mineig      = zeros(1,n_r);
figure(1);
clf;

for b = 1 : n_basis
    K           = reshape(B0_r(:,b), [n_r n_r]);
    lam         = eig(K);
    plot(lam);
    hold on;
end

figure(2);
imagesc(K);
