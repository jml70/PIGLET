addpath([pwd '/../misc/']);
makepath;

%% input parameters
src_dir             = 'L:\turtle\p512';
simname             = 'p512';
recon_pat           = '%s/downsample%dx/t%06d/noise0/s%04d-t0-32.mat';

downsample          = 32;
tstep               = 8160;
sampleid            = 1;

font_size           = 28;
fig_offset          = 10;

%% load reconstruction
src_file            = sprintf(recon_pat, src_dir, downsample, tstep, sampleid);
fprintf('loading reconstruction from %s\n', src_file);
fs                  = load(src_file);
x1ref               = fs.x1ref;
x2ref               = fs.x2ref;
x3ref               = fs.x3ref;
xp                  = fs.xp{1};
up                  = fs.up{1};
flow                = fs.flow;
domain_lim          = fs.domain_lim;

flow.u_prime        = sqrt(2/3*flow.moments.tke(end));
flow.tau_eta        = flow.moments.enstrophy(end).^-0.5;
flow.eta            = sqrt(flow.parameters.nu*flow.tau_eta);
x1vec               = fs.x1vec;
x2vec               = fs.x2vec;
x3vec               = fs.x3vec;
n_t                 = length(fs.t);

%% evaluate vorticity derivative in time
dx1             = mean(diff(fs.x1vec));
dx2             = mean(diff(fs.x2vec));
dx3             = mean(diff(fs.x3vec));  
dt              = mean(diff(fs.t));
dudt_lhs        = (fs.ui_recon_t{2} - fs.ui_recon_t{1})/dt;% Eulerian derivative
dwdt_lhs        = curln(dudt_lhs, dx1, dx2, dx3);% dw/dt
nu              = fs.flow.parameters.nu;

%% evaluate RHS
dwdt_rhs        = 0;
for it = 1:n_t
    u_field     = fs.ui_recon_t{it};% velocity
    w_field     = curln(u_field, dx1, dx2, dx3);% vorticity
    l_field     = cross(u_field, w_field, 4);   % u x w
    dwdt_field  = curln(l_field, dx1, dx2, dx3);% curl(u x w)
    dwdt_field  = dwdt_field + nu * lap(w_field, dx1, dx2, dx3);
    dwdt_rhs    = dwdt_rhs + dwdt_field/n_t;
end

%% report
R = corrcoef(dwdt_lhs(:), dwdt_rhs(:));
fprintf('correlation coefficient: %g\n', R(1,2));

%% compare
figure(1);
clf;
plot(dwdt_lhs(:), dwdt_rhs(:), '.');
axis equal tight;
p = polyfit(dwdt_lhs(:), dwdt_rhs(:), 1);
dwdt_range = [min(dwdt_lhs(:)) max(dwdt_rhs(:))];
hold on;
plot(dwdt_range, polyval(p,dwdt_range), 'k-','linewidth',2);
plot(dwdt_range, dwdt_range, 'k--','linewidth',2);

