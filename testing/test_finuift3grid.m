%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% test interpolating a 3D signal with nuift3grid

%% input parameters
N       = [192 192 192];
domain  = [.2 .2 .2];
n_pts   = 1e5;
n_reps  = 3;
b_use_MATLAB=true;
tol     = 1e-6;
n_trials= 1;
precision= 'double';

%% define grid
x1      = (0:N(1)-1)/N(1) * domain(1);
x2      = (0:N(2)-1)/N(2) * domain(2);
x3      = (0:N(3)-1)/N(3) * domain(3);
k1      = [0:(N(1)-1)/2, -N(1)/2:-1] * 2*pi/domain(1);
k2      = [0:(N(2)-1)/2, -N(2)/2:-1] * 2*pi/domain(2);
k3      = [0:(N(3)-1)/2, -N(3)/2:-1] * 2*pi/domain(2);

[x1m,x2m,x3m]=ndgrid(x1,x2,x3);
[k1m,k2m,k3m]=ndgrid(k1,k2,k3);

%% create a random sinusoid signal
rng(1);
ik1     = 2;randi(N(1));
ik2     = 3;randi(N(2));
ik3     = 1;randi(N(3));
k1_test = k1(ik1);
k2_test = k2(ik2);
k3_test = k3(ik3);

phi     = rand(3,1)*2*pi;
f_phys  =  cos(k1_test*x1m + phi(1)) ...
        .* cos(k2_test*x2m + phi(2)) ...
        .* cos(k3_test*x3m + phi(3));
f_phys  = cast(f_phys, precision);
fprintf('wavenumber %g %g %g\n', ik1,ik2,ik3);
fprintf('phase      %g %g %g\n', phi);

% G       = fspecial3('gaussian', [16 16 16], 2);
% f_phys  = randn(N);
% f_phys  = imfilter(f_phys,G,'circular');


%% generate a set of query points
x_query = diag(domain*.9) * rand(3,n_pts) + domain(:)*.05;
x_query = x_query/2;
ix3=16;

%% interpolate exactly
f_ref   = cos(k1_test*x_query(1,:)+phi(1)) ...
        .*cos(k2_test*x_query(2,:)+phi(2)) ...
        .*cos(k3_test*x_query(3,:)+phi(3));
f_ref   = f_ref(:);
% 
% f_ref   = interpn(x1, x2, x3, f_phys, x_query(1,:), x_query(2,:), x_query(3,:), 'spline', nan);
% f_ref   = f_ref(:);


%% create repeats
f_phys  = f_phys .* reshape(1:n_reps,[1 1 1 n_reps]);
f_ref   = f_ref  .* (1:n_reps);
f_four  = fft(fft(fft(f_phys, [], 3), [], 2), [], 1);

%% linear interpolation
tic;
f_linear= zeros(n_pts, n_reps);
%f_phys  = real(fft(ifftn(f_four),[],4));
for k = 1 : n_reps
    f       = ifftn(f_four(:,:,:,k));
    %f_linear(:, k) = interpn(x1,x2,x3,f,x_query(1,:), x_query(2,:), x_query(3,:), 'spline');
end
t_linear = toc;
fprintf('linear interpolation took %g s\n', t_linear);

%% interpolate using finuift3grid

tic;
for t = 1 : n_trials
    f_interp= finuift3grid(k1,k2,k3,f_four,x_query', tol);
end
t_interp= toc/n_trials;

fprintf('finuift3grid took %0.3fs to interpolate %d x %d points\n', t_interp, n_pts, n_reps);
fprintf('|Im(f)| = %g\n', norm(imag(f_interp)));
f_interp= real(f_interp);

fprintf('|f-f_interp| = %g\n', norm(f_interp-f_ref));
fprintf('|f| = %g\n', norm(f_ref));
return;
%% compare
figure(1);
clf;
plot(f_ref, f_interp, '.')

%% plot
figure(2);
clf;
surf(x1, x2, f_phys(:,:,ix3)');
hold on;
plot3(x_query(1,:), x_query(2,:), f_ref(:,1), 'k.');
plot3(x_query(1,:), x_query(2,:), f_interp(:,1), 'ro');


