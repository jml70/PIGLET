%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% test finite difference evaluation of Q field 

%% input parameters
n_grid  = [8 8 8];
domain  = [1 1 1];
n_trials= 10;
n_elem  = prod(n_grid);
dU_mag  = 1e-6;

%% define grid
x1      = linspace(0, domain(1), n_grid(1));
x2      = linspace(0, domain(2), n_grid(2));
x3      = linspace(0, domain(3), n_grid(3));
[x1m,x2m,x3m] = ndgrid(x1,x2,x3);
dx1     = mean(diff(x1));
dx2     = mean(diff(x2));
dx3     = mean(diff(x3));

%% define velocity field
% uniform velocity gradient
vgt     = randn(1,1,1,3,3);
u       = vgt(1,1,1,:,1).*x1m + vgt(1,1,1,:,2).*x2m + vgt(1,1,1,:,3).*x3m;
vgt     = squeeze(vgt);
Q_ref   = trace(vgt^2);

%% evaluate Q field
fprintf('evaluating field and gradient:\n')
[Q,dQdU]= qfield(u, dx1, dx2, dx3);
fprintf('error in Q: %g\n', norm(Q-Q_ref,'fro'));

%% evaluate a small random perturbation
fprintf('evaluating %d trial perturbations\n', n_trials);
dQ      = zeros(n_elem, n_trials);
dQ_fd   = zeros(n_elem, n_trials);
for t = 1 : n_trials
    dU          = randn([n_grid 3]) * dU_mag;
    Qprime      = qfield(u + dU, dx1, dx2, dx3);
    dQ_fd(:,t)  = Qprime(:) - Q(:);
    dQ(:,t)     = dQdU * dU(:);
end
fprintf('error in dQ: %g\n', norm(dQ-dQ_fd,'fro'));

%% plot
figure(1);
clf;
plot(dQ_fd, dQ, '.');
