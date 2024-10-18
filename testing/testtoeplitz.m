N=111*3;
n_iter=1000;

x=randn(N,1);
S=toeplitz(x);
tic;
for n=1:n_iter
    lam=eig(S);%eigs(S,1,'smallestreal');
end
toc;