%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% hit_to_homogeneous.m
% convert a HIT isotropic GP to a homogeneous GP model

%% input parameters
% change this path to where you have saved the PIGLET dataset
src_dir             = 'L:\ptvdata\PIGLET\hit\';
% specify which dataset to process
dataset             = 'bigbox32x/noise1';
% specify where the IsotropicGP model is saved
hit_model_pat       = '%s/%s/models/IsotropicGP.mat';
% specify where you would like to save the HomogeneousGP model
hom_model_pat       = '%s/%s/models/HomogeneousGP128.mat';
% font size for plots
font_size           = 24;
% flag to enable or disable trunctation of high wavenumber modes
truncate            = false; 

%% load HIT isotropic GP model
hit_model_file     = sprintf(hit_model_pat, src_dir, dataset);
hom_model_file     = sprintf(hom_model_pat, src_dir, dataset);
fprintf('loading %s\n', hit_model_file);
fs                  = load(hit_model_file);
hit                 = fs.gpmodel;
flow                = hit.flow; % metadata about this flow
u_var               = mean(hit.variance([0;0;0]));
u_prime             = sqrt(u_var);

fprintf('done\n');

%% create homogeneous GP model
% increase resolution to account for periodicity of the homogeneous GP model
n_grid              = hit.n_x; 
% spacing between grid elements
dx                  = 2 * hit.domainSize ./ (hit.n_x-1);
domainSize          = n_grid .* dx;
domainSize0         = hit.n_x .* dx; % original periodic box size
% create uniform grid 
x1pad               = hit.x1vec(1) + (0 : (n_grid(1)-1)) / n_grid(1) * domainSize(1);
x2pad               = hit.x2vec(1) + (0 : (n_grid(2)-1)) / n_grid(2) * domainSize(2);
x3pad               = hit.x3vec(1) + (0 : (n_grid(3)-1)) / n_grid(3) * domainSize(3);
fprintf('creating HomogeneousGP model on %dx%dx%d grid\n', n_grid(1), n_grid(2), n_grid(3));
hom                 = HomogeneousGP(x1pad, x2pad, x3pad);
% initialise with spectrum and mean flow from HIT
hom.fromIsotropicGP(hit, 'Truncate', truncate);

fprintf('done\n');

%% compare two-point correlation
rvec                = [1;0;0]*(hom.x1vec - hom.x1vec(1));
R_hom               = hom.covarianceTensor(rvec, [0;0;0]); % 3,n1,3,1
R_hom               = permute(R_hom, [2 1 3 4]); % n1,3,3
R_hit               = hit.covarianceTensor(rvec, [0;0;0]); % 3,1,3,n1
R_hit               = permute(R_hit, [2 1 3 4]); % n1,3,3

%% compute energy spectral density
k1vec               = hom.k1vec;
delta_k             = diff(k1vec(1:2)); % spectral resolution
E11_hom             = abs(fft(R_hom(:,1,1))) / delta_k / n_grid(1);
kappa               = hom.k1vec(hom.k1vec > 0);
kfine               = logspace(log10(hom.k1vec(2)), log10(max(hom.k1vec)), 1000);
E3D_hit             = hit.energySpectralDensity(kappa);
E3D_fine            = hit.energySpectralDensity(kfine);

% check: compute TKE from spectra
E3D_tke             = trapz(kfine, E3D_fine); 
E11_tke             = 3/2 * sum(E11_hom * delta_k);
hom_tke             = 1/2 * trace(hom.R00);

%% check incompressibility
u_weights           = randn(3*prod(hom.n_x), 1);
u_weights           = hom.toTensorWeights(u_weights, 'Normalised', true);
u_phys              = ifft(ifft(ifft(u_weights,[],5),[],4),[],3);
u_phys              = permute(u_phys,[3 4 5 1 2]);
[k1m,k2m,k3m]       = ndgrid(hom.k1vec, hom.k2vec, hom.k3vec);
kmat                = permute(cat(4, k1m, k2m, k3m), [4 5 1 2 3]);
u_dot_k             = pagemtimes(kmat, 'ctranspose', u_weights, 'none');
u_dot_k             = squeeze(u_dot_k);
K_dot_k             = pagemtimes(hom.kernelFactor, 'ctranspose', kmat, 'none');
fprintf('max divergence error: %g\n', max(abs(u_dot_k(:))));
fprintf('norm(imag(u)) = %g\n', norm(imag(u_phys),'fro'));

%% save homogeneous GP model
fprintf('saving %s\n', hom_model_file);
fs.gpmodel          = hom;
save(hom_model_file, '-struct', 'fs', '-v7.3');
fprintf('done\n');

%% report Reynolds stress tensor
Rij                 = hom.R00;
fprintf('Rij/u''^2 = \n');
disp(Rij/u_var);

%% plot comparison of models
figure(10);
clf;
layout = tiledlayout(2,3,'TileSpacing','Compact','Padding','Compact');

for i = 1 : 3
    for j = i : 3
        if i == j
            nexttile(i, [1 1]);
        else
            nexttile(3+i, [1 1]);
            disp([i j])
        end
        plot(rvec(1,:)/flow.eta, R_hom(:,i,j)/u_var, '-', 'DisplayName', 'Hom','Linewidth',2);
        hold on;
        plot(rvec(1,:)/flow.eta, R_hit(:,i,j)/u_var, 'x-', 'DisplayName', 'HIT');
    
        plot([1 1]*domainSize0(1), [-1 1], 'k--', 'HandleVisibility','off')
    
        pbaspect([4/3 1 1]);
        box on;
        xlabel('$r$','Interpreter','latex','FontSize',font_size);
        ylabel(sprintf('$R_{%d%d}(r)/{u''}^2$',i,j),'Interpreter','latex','FontSize',font_size);
        set(gca,'FontSize',font_size,'TickLabelInterpreter','latex');
        ylim([-0.2 1]);
    end
end

%% plot energy spectral density
figure(11);
clf;

loglog(kfine * flow.eta, E3D_fine, 'k-', 'DisplayName', '$E_{3D}$ fit', 'linewidth',2);
hold on;
loglog(hom.k1vec(hom.k1vec>0) * flow.eta, E11_hom(hom.k1vec>0), 'k--', 'DisplayName', '$E_{11}$ fit', 'linewidth',2);
E_k41 = 1.5 * flow.epsilon^(2/3)*kfine.^(-5/3); % Equation 6.239 from Pope(2000) with C=1.5
loglog(kfine * flow.eta, E_k41, 'k--', 'DisplayName', '$1.5 \epsilon^{2/3}\kappa^{-5/3}$')
ylabel('$E_{11}(\kappa)$', 'interpreter', 'latex', 'fontsize', font_size);
set(gca,'fontsize',font_size,'ticklabelinterpreter','latex');
ylim([1e-10 1]);
xlim([k1vec(2)*flow.eta max(k1vec)*flow.eta]);
set(legend,'interpreter','latex','location','south')
pbaspect([4/3 1 1]);
set(gca,'ytick',10.^(-12:2:0));
set(gca,'xtick',10.^(-4:1));
