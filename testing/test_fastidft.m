M           = 32;
N           = 65;

%% define some random weights
rho         = rand(1,1,N);

g           = randn(M,M,N); % random real valued residual
f           = g.*rho;       % weighted real valued residual
G           = fft(g,[],3);  % Fourier transform of real valued residual
F           = fft(f,[],3);  % Fourier transform of weighted residual

Lambda      = idftmtx(rho(:));
W           = Lambda.' * Lambda;

Z_ref       = zeros(M,M,N);
for p = 1 : N
    Z_ref(:,:,p) = sum(G .* shiftdim(W(:,p), -2), 3);
end

Z           = ifft(ifft(G, [], 3) .* rho.^2, [], 3);

err         = Z - Z_ref;
norm(err(:),'fro')

figure(1);
clf;
hold on;
plot(imag(Z(:)), imag(Z_ref(:)), '.')
plot(real(Z(:)), real(Z_ref(:)), '.')

