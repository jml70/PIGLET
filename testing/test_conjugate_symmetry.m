% 
N = [256 256 256];
x = randn(N);
X = fft(fft(fft(x,[],3),[],2),[],1);

ik1p = [1 N(1):-1:2];
ik2p = [1 N(2):-1:2];
ik3p = [1 N(3):-1:2];

X_conj_diff = X - conj(X(ik1p,ik2p,ik3p));
fprintf('difference in conjugate pairs:\n')
disp(norm(X_conj_diff,'fro'))

% flatten 
X_flat = real(X(:)) + imag(X(:));

% unflatten
X1 = reshape(X_flat, N) * (1 + 1i);
X1 = 0.5 * (X1 + conj(X1(ik1p,ik2p,ik3p)));

% difference in X
fprintf('error unpacking:\n');
disp(norm(X-X1,'fro'))

% generate random sample
X = randn(N) + 1i*randn(N);
X = 0.5*(X + conj(X(ik1p,ik2p,ik3p)));
x = ifft(ifft(ifft(X,[],3),[],2),[],1);
fprintf('remaining imaginary part: \n');
disp(norm(imag(x),'fro'))

%% time enforcement of conjugate symmetry
T= 50;

fprintf('enforcing conjugate symmetry using naive method:\n')
tic;
for t = 1 : T
    X = 0.5 * (X + conj(X(ik1p,ik2p,ik3p)));
end
toc;

fprintf('enforcing conjugate symmetry using fft method:\n')
tic;
for t = 1 : T
    x = ifft(ifft(ifft(X)));
    x = real(x);
    X = fft(fft(fft(x)));
end
toc;
