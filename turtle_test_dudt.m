addpath([pwd '/../misc/']);
makepath;

%% input parameters
src_dir             = 'L:\turtle\p512';
simname             = 'p512';
recon_pat           = '%s/downsample%dx/t%06d/noise0/s%04d-t0-32.mat';
subdomain_range     = 1:512;

downsample          = 32;
tstep               = 8160;

font_size           = 28;
fig_offset          = 10;

%% iterate over reconstruction
n_sample            = length(subdomain_range);

for s = 1 : n_sample
    %% load
    sampleid            = subdomain_range(s);
    src_file            = sprintf(recon_pat, src_dir, downsample, tstep, sampleid);
    fprintf('loading reconstruction from %s\n', src_file);
    fs                  = load(src_file);
    x1ref               = fs.x1ref;
    x2ref               = fs.x2ref;
    x3ref               = fs.x3ref;
    flow                = fs.flow;
    domain_lim          = fs.domain_lim;
    
    flow.u_prime        = sqrt(2/3*flow.moments.tke(end));
    flow.tau_eta        = flow.moments.enstrophy(end).^-0.5;
    flow.eta            = sqrt(flow.parameters.nu*flow.tau_eta);
    x1vec               = fs.x1vec;
    x2vec               = fs.x2vec;
    x3vec               = fs.x3vec;
    n_t                 = length(fs.t);
    n_grid              = [length(x1vec) length(x2vec) length(x3vec)];
    dx1                 = mean(diff(x1vec));
    dx2                 = mean(diff(x2vec));
    dx3                 = mean(diff(x3vec));
    
    %% evaluate du/dt from gradient
    for it = 1 : n_t
        %{
        % evaluate u_j du_i / dx_j
        u_field         = fs.ui_recon_t{it};
        dudx_field      = zeros([n_grid, 3, 3]);
        [dudx_field(:,:,:,:,1), dudx_field(:,:,:,:,2), dudx_field(:,:,:,:,3)] = ...
            gradient_o4(u_field, dx1, dx2, dx3);
        ududx_field     = sum(dudx_field .* reshape(u_field, [n_grid 1 3]), 5);
        % interpolate convective derivative field
        ududx_interp    = zeros(size(fs.xp{it}));
        for c = 1 : 3
            ududx_interp(c,:)= interpn(fs.x1vec, fs.x2vec, fs.x3vec, ududx_field(:,:,:,c), ...
                fs.xp{it}(1,:), fs.xp{it}(2,:), fs.xp{it}(3,:), 'spline', 0);
        end
        dudt_interp     = fs.ap_ref{it} - ududx_interp;
        %}
        % save
        fs.ap{it}       = cross(fs.ap_ref{it}, fs.up{it});
    end

    %% save
    fprintf('saving to %s\n', src_file);
    save(src_file,'-struct','fs');
end

