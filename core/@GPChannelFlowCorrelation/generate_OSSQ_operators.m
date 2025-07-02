function [L,M,Q,U0] = generate_OSSQ_operators(obj, ky, kz, x1, DM, nufun)
    % [L,M,Q,U0] = generate_OSSQ_operators(obj, ky, kz)
    %
    % Input:
    %   ky      streamwise wavenumber
    %   kz      spanwise wavenumber
    %   x1      elements for chebyshev discretisation
    %   DM      differentiation matrix for Chebyshev discretisation
    %   nuT     eddy viscosity function handle
    % Output:
    %   L       Linear operator (OS and SQ)
    %   M       Mass matrix
    %   Q       Weight matrix for enforcing energy norm
    %
    % Authors:
    %   Sean Symon?
    %   John Lawson
    arguments
        obj   (1,1)     GPChannelFlowCorrelation
        ky    (1,1)
        kz    (1,1)
        x1    (1,:)
        DM    (:,:,2)
        nufun (1,1)     function_handle = @(z) ones(size(z));
    end

    
    N       = length(x1);
    I       = eye(N-2);
    Z       = zeros(N-2,N-2);
        
    D1      = DM(2:N-1,2:N-1,1);
    D2      = DM(2:N-1,2:N-1,2);
    [~,D4]  = cheb4c(N); 
    
    % mean velocity profile, assumed symmetric around x2=0
    [~,U0] = obj.reynolds([-1;0;0]*abs(x1(:).'), zeros(3,length(x1)));
    U0      = U0(2,:).';% streamwise velocity component
    % normalise by friction velocity
    %utau=6.3980e-2;
    %U0      = U0/utau;
    U0y     = DM(:,:,1)*U0;
    U0yy    = DM(:,:,2)*U0;
    
    U0      = U0(2:N-1);
    U0y     = U0y(2:N-1);
    U0yy    = U0yy(2:N-1);
    
    % eddy viscosity model
    nuT     = obj.nu * nufun(x1(:));
    DnuT    = DM(:,:,1)*nuT;
    DnuT2   = DM(:,:,1)*DnuT;
    
    % Linear operators and mass matrix
    k2      = ky^2 + kz^2;
    k4      = k2^2;
    L_OS    = 1i*ky*diag(U0)*(k2*I-D2) + 1i*ky*diag(U0yy) + ...
                diag(nuT(2:N-1))*(D4 - 2*k2*D2 + k4*I) + ...
                1*2*diag(DnuT(2:N-1))*D1*(D2-k2*I) + ...
                1*diag(DnuT2(2:N-1))*(D2 + k2*I);
    L_SQ    = 1i*ky*diag(U0) + diag(nuT(2:N-1))*(k2*I-D2) - 1*diag(DnuT(2:N-1))*D1;

    L_C     = 1*1i*kz*diag(U0y);
    
    L = [L_OS, Z; L_C, L_SQ];
    M = [(k2*I-D2), Z; Z, I];

    %% Generate weight matrix for energy norm
    if nargout < 3
        return;
    end
    [~,IWT] = clencurt(N-1);
    IWT     = diag(IWT);
    IW      = IWT(2:end-1,2:end-1);
    D       = DM(:,:,1);
    QvT     = (D'*IWT*D/k2 + IWT);
    Qv      = QvT(2:end-1,2:end-1);
    Qeta    = IW/k2;
    Q       = [Qv, Z; Z, Qeta];
    