P = 65;
Q = 33;

%% define weighting function
p_prime = [1 P:-1:2];
q_prime = [1 Q:-1:2];

rho_p   = xcorr(ones((P+1)/2,1));
rho_q   = xcorr(ones(1,(Q+1)/2));
rho     = rho_p.*rho_q / (P*Q);

% create a random weighting function
%rho     = rand(P,Q);
% ensure it has suitable symmetry
%rho     = 1/2*(rho(p_prime,:)+rho);
%rho     = 1/2*(rho(:,q_prime)+rho);

%% 
f = randn(P, Q);
F = fft2(f);

%% evaluate dft directly
f_direct= zeros(P, Q);
p       = (0 : (P-1)).';
q       = 0 : (Q-1);
v_p     = exp(+2*pi*1i*p / P);
w_q     = exp(+2*pi*1i*q / Q);
[pp,qq] = ndgrid(p, q);
v_pp    = exp(+2*pi*1i*pp/ P);
w_qq    = exp(+2*pi*1i*qq/ Q);


for m = 0 : P-1
    for n = 0 : Q-1
        f_direct(m+1,n+1) = sum(sum(F .* v_pp.^m .* w_qq.^n)) / (P*Q);
    end
end

norm(imag(f_direct))
norm(real(f_direct))
f_direct = real(f_direct);
norm(f_direct - f, 'fro')

%% check symmetry
[pp,qq]= ndgrid(1:P, 1:Q);
[pp_prime, qq_prime] = ndgrid(p_prime, q_prime);
pq_prime = sub2ind([P Q], pp_prime, qq_prime);
pq       = sub2ind([P Q], pp, qq);

n_indep  = (P*Q-1)/2 + 1; % number of independent fourier modes
norm(F - conj(F(pq_prime)), 'fro')

%[pq_prime,ord]=sort(pq_prime(:));
%pq       = pq(ord);

%% truncate
F_truncated = zeros(P, Q);

r           = [1, (1:n_indep-1)+Q]; % index of retained modes
rprime      = pq_prime(r);          % conjugate pair of retained modes
assert(isempty(intersect(r(2:end),rprime(2:end))), 'expected intersection of r and r'' to be empty');
% complex coefficients
u_r         = v_pp(r);
v_r         = w_qq(r);
u_rprime    = v_pp(rprime);
v_rprime    = w_qq(rprime);
% weights of modes
w_r         = 1/(P*Q) * ones(n_indep,1);
w_r(1)      = w_r(1)/2; %half weight for DC mode

% expect v_r and v_r' to be conjugate pairs
norm(u_r - conj(u_rprime))
norm(v_r - conj(v_rprime))


F_truncated(r)      = F(r);
F_truncated(rprime)  = conj(F(r));
f_truncated= ifft2(F_truncated);

norm(f - f_truncated, 'fro')

%% evaluate Lambda_rs
Lambda_pos  = zeros(n_indep, n_indep);
Lambda_neg  = zeros(n_indep, n_indep);

for m = 0 : P-1
    for n =  0 : Q-1
        Lambda_pos = Lambda_pos + (w_r(:).*u_r(:).^m.*v_r(:).^n) .* conj(w_r.*u_r.^m.*v_r.^n) * rho(m+1,n+1);
        Lambda_neg = Lambda_neg + (w_r(:).*u_r(:).^m.*v_r(:).^n) .*     (w_r.*u_r.^m.*v_r.^n) * rho(m+1,n+1);
    end
end
fprintf('|Im(L^+)| = %g\n', norm(imag(Lambda_pos)));
fprintf('|Im(L^-)| = %g\n', norm(imag(Lambda_neg)));
fprintf('|Re(L^+)| = %g\n', norm(real(Lambda_pos)));
fprintf('|Re(L^-)| = %g\n', norm(real(Lambda_neg)));
fprintf('|L^+ - tr(L^+)| = %g\n', norm(Lambda_pos-Lambda_pos','fro'));
fprintf('|L^- - tr(L^-)| = %g\n', norm(Lambda_neg-Lambda_neg','fro'));

Lambda_pos = real(Lambda_pos);
Lambda_neg = real(Lambda_neg);

%% show mode coefficients
figure(1);
subplot(1,2,1);
imagesc(Lambda_pos);
axis equal tight;
colorbar;

subplot(1,2,2);
imagesc(Lambda_neg);
axis equal tight;
colorbar;
