% test parallel performance of pagemtimes
N = 256;
T = 10;

%% with all nonzero
w = randn(3,1,N,N,N)+1i*randn(3,1,N,N,N);
K = randn(3,3,N,N,N);%+1i*randn(3,2,N,N,N);
K = complex(K);
tic;
for t = 1 : T
    Kw = pagemtimes(K,'none',w,'none');
end
toc;

%% with zeros
K0 = zeros(3,3,N,N,N);% + 1i*eps;
tic;
for t = 1 : T
    K0w = pagemtimes(K0,'none',w,'none');
end
toc;

