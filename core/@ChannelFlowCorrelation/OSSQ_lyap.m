function covar = OSSQ_lyap(obj, x1, ky, kz, N, nufun)
    % % modes = OSSQ_lyap(obj, kx, kz, N)
    % 
    % solve Lyapunov equation for turbulent channel flow
    %
    % Input:
    %   x1obs   locations of points in x1 direction for observation
    %   ky      streamwise wavenumber
    %   kz      spanwise wavenumber
    %   N       number of elements for spatial discretisation
    %   nufun   eddy viscosity profile function
    %
    % Output:
    %   covar   (3*length(x1), 3*length(x1))  covariance matrix 

    if ky==0 && kz==0
        covar =zeros(3*length(x1));
        return;
    end

    %% create differentiation matrices
    [x1cheb,DM] = chebdif(N,2);

    %% create operators
    [L1,M1] = obj.generate_OSSQ_operators(ky, kz, x1cheb, DM, nufun);
    k = ky^2+kz^2;
    I = eye(N-2);
    Z = zeros(N-2,N-2);
    DY = DM(2:N-1,2:N-1,1);
    B =  M1\[-1i*ky*DY, -k*I, -1i*kz*DY ; ...
              1i*kz*I,     Z, -1i*ky*I ];

    %% solve Lyapunov equation
    %X = lyap(-M1\L1,B*B');
    %Corrs = C*X*C';
    X       = lyap(-M1\L1, B*B');

    %% construct observation matrix
    % observation matrix C on Chebyshev grid
    C1_cheb = 1/k * [k*I, Z];             % wall normal velocity component
    C2_cheb = 1/k * [1i*ky*DY -1i*kz*I];  % streamwise
    C3_cheb = 1/k * [1i*kz*DY  1i*ky*I];  % spanwise
    % interpolate
    C1_obs  = interp1(x1cheb(2:end-1), C1_cheb, x1, 'spline', 0);
    C2_obs  = interp1(x1cheb(2:end-1), C2_cheb, x1, 'spline', 0);
    C3_obs  = interp1(x1cheb(2:end-1), C3_cheb, x1, 'spline', 0);
    C_obs   = [C1_obs; C2_obs; C3_obs];

    %% build covariance matrix
    covar   = C_obs * X * C_obs';