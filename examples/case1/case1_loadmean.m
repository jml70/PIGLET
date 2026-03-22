function [V, flow] = case1_loadmean(mean_file)
    % [V, flow] = case1_loadmean(mean_file)
    % load mean velocity field from
    % datasets downloaded from:
    %   http://newton.dma.uniroma1.it/square_duct/
    % corresponding to simulations in
    % https://www.cambridge.org/core/journals/journal-of-fluid-mechanics/article/direct-numerical-simulation-of-forced-thermal-convection-in-square-ducts-up-to-retau-approx-2000/F0E2CE816266A4CBEDC974F720126CCC
    %
    % Input:
    %   mean_file path to .dat file
    % Output:
    %   V.U     (ny,nz,3)   components of mean flow in x2-x3 direction
    %   V.uu    (ny,nz,3,3) Reynolds stress tensor 
    %   V.x     x coordinate of simulation
    %   V.y     y coordinate of simulation
    %   V.z     z coordinate of simulation

    %% fixed parameters of simulation    
    h           = 0.1; % half height, m
    U_bulk_ref  = 0.2; % bulk velocity, reference value, m/s
    nu          = 1e-6; % kinematic viscosity of liquid
    rho         = 1000; % density, kg/m^3
    L           = 6*pi*h; % length of domain
    nx          = 2048; % for Re_tau = 1000 simulation
    
    %% load mean profile from DNS
    rawdata     = readmatrix(mean_file, 'NumHeaderLines', 20);
    n_ref       = size(rawdata,1);
    x3ref       = (1+rawdata(:,1)) * h; % z coordinate
    x2ref       = (1+rawdata(:,2)) * h; % y coordinate
    U1ref       = rawdata(:,3) * U_bulk_ref; % mean streamwise velocity
    U2ref       = rawdata(:,5) * U_bulk_ref; % 
    U3ref       = rawdata(:,6) * U_bulk_ref;
    Uiref       = cat(2, U1ref, U2ref, U3ref);% all components of mean flow, as field
    U1ref_utau  = rawdata(:,4);
    % get friction velocity 
    p_utau      = polyfit(U1ref_utau, U1ref, 1);
    u_tau_ref   = p_utau(1);
    delta_nu_ref= nu/u_tau_ref;
    % get reynolds stress
    uiuj_ref    = zeros(n_ref,3,3);
    uiuj_ref(:,1,1) = rawdata(:,7) * u_tau_ref^2; % uu
    uiuj_ref(:,2,2) = rawdata(:,8) * u_tau_ref^2; % vv
    uiuj_ref(:,3,3) = rawdata(:,9) * u_tau_ref^2; % ww
    uiuj_ref(:,1,2) = rawdata(:,10) * u_tau_ref^2; % uv
    uiuj_ref(:,2,1) = rawdata(:,10) * u_tau_ref^2; % uv
    uiuj_ref(:,1,3) = rawdata(:,11) * u_tau_ref^2; % uw
    uiuj_ref(:,3,1) = rawdata(:,11) * u_tau_ref^2; % uw
    uiuj_ref(:,2,3) = rawdata(:,12) * u_tau_ref^2; % uw
    uiuj_ref(:,3,2) = rawdata(:,12) * u_tau_ref^2; % uw
    % reshape, these are ordered so that x2 is increasing along first dimension
    % x3 is increasing along second dimension
    sz_ref      = [256 256];
    x2ref       = reshape(x2ref, sz_ref);
    x3ref       = reshape(x3ref, sz_ref);
    x2ref       = x2ref(:,1)';
    x3ref       = x3ref(1,:);
    Ui_ref      = reshape(Uiref, [sz_ref 3]);
    uiuj_ref    = reshape(uiuj_ref, [sz_ref 3 3]);
    % pad with symmetry
    Ui_ref      = padarray(Ui_ref  , [sz_ref 0  ], 'symmetric', 'post');
    uiuj_ref    = padarray(uiuj_ref, [sz_ref 0 0], 'symmetric', 'post');
    x2ref       = [x2ref 2*h-flip(x2ref)];
    x3ref       = [x3ref 2*h-flip(x3ref)];
    % fix antisymmetry of v and w velocity components
    Ui_ref(x2ref>h,:,2) = -Ui_ref(x2ref>h,:,2);
    Ui_ref(:,x3ref>h,3) = -Ui_ref(:,x3ref>h,3);
    % pad with boundary condition
    Ui_ref      = padarray(Ui_ref  , [1 1 0  ], 0, 'both');
    uiuj_ref    = padarray(uiuj_ref, [1 1 0 0], 0, 'both');
    x2ref       = [0 x2ref 2*h];
    x3ref       = [0 x3ref 2*h];

    %% create reference structure with details about this flow
    flow        = struct();
    flow.h      = h;
    flow.U_bulk = U_bulk_ref;
    flow.u_tau  = u_tau_ref;
    flow.nu     = nu;
    flow.delta_nu= delta_nu_ref;
    flow.epsilon= 2*U_bulk_ref*u_tau_ref^2/h;
    flow.eta    = (nu^3/flow.epsilon)^(1/4);
    flow.rho    = rho;

    %% store
    V.U     = Ui_ref;
    V.uu    = uiuj_ref;
    V.x     = (0:nx-1)/nx * L;
    V.y     = x2ref;
    V.z     = x3ref;
end