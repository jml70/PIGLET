function [resnorm, grad] = dft2residual(flatx, Y, C, rho, symflag)
    % [resnorm, grad] = dft2residual(X, Y, C, rho)
    %
    % evalate the sum of squares residual based on the Frobenius norm of
    %          P   Q
    %   res = sum sum ||F(:,:,i,j)||^2 .* rho(:,:,i,j)
    %         i=1 j=1
    % where the matrices F_i are defined by
    %   F   = ifft(ifft(G, P, 3), Q, 4)
    % with
    %   G(:,:,i,j) = C{i,j} * J_ij * C_{i,j}' - Y_{i,j}
    %
    %   J_i = L_i*L_i' is a positive definite matrix parametrised by X_i
    %   Y_i is the objective in Fourier space
    %   C_i is a weighting matrix
    arguments
        flatx       (:,1)   
        Y           (:,:,:,:)
        C           (:,:,:,:)
        rho         (:,:,:,:) {mustBeNonnegative}
        symflag     (1,:) {mustBeMember(symflag,{'symmetric','nonsymmetric'})} = 'nonsymmetric'
    end

    % flag to handle symmetric (real-valued) inverse transform
    issym       = strcmpi(symflag, 'symmetric');
    % flag to use GPU acceleration
    usegpu  = gpuDeviceCount() > 0;
    
    % validate size of inputs
    n_basis = size(rho, 1);     % number of observables
    P       = size(rho, 3);     % number of Fourier modes in k2 direction
    Q       = size(rho, 4);     % number of Fourier modes in k3 direction
    assert(size(rho,2)==n_basis, 'weight matrix rho must be a N x N x P x Q array, same size as Y');
    assert(mod(P,2)==1, 'expected number of Fourier modes to be odd');
    assert(mod(Q,2)==1, 'expected number of Fourier modes to be odd');
    Qhalf   = (Q+1)/2;          % size of truncated modes in k3 direction
    assert(size(C,3) == P, 'expected size(C,3) to be same as size(rho,1)');
    assert(size(Y,3) == P, 'expected size(Y,3) to be same as size(rho,1)');
    assert(size(C,4) == Q || (size(C,4) == Qhalf && issym), 'expected size(C,4) to be size(rho,2) or (1+size(rho,2))/2');
    assert(size(Y,4) == Q || (size(Y,4) == Qhalf && issym), 'expected size(Y,4) to be size(rho,2) or (1+size(rho,2))/2');

    n_modes     = size(C, 2);   % number of independent modes 
    assert(size(C,1) == n_basis, 'expected size(C,2) to be consistent with weights rho');
    assert(size(Y,1) == n_basis && size(Y,2) == n_basis, 'expected size(Y,[1 2]) to be consistent with C');
    
    %% reshape objective variable x
    X       = reshape(flatx, n_modes, n_modes, P, []);
    assert(size(X,4) == Q || (size(X,4) == Qhalf && issym), 'expected X to be consistent with size of C and Y')

    %% truncate data in case of symmetric input
    if issym
        Qhalf=(Q+1)/2;
        if size(X,4) > Qhalf
            X=X(:,:,:,1:Qhalf);%X(:,:,:,(Qhalf+1):end) = [];
        end
        if size(Y,4) > Qhalf
            Y=Y(:,:,:,1:Qhalf);%Y(:,:,:,(Qhalf+1):end) = [];
        end
        if size(C,4) > Qhalf
            C=C(:,:,:,1:Qhalf);%C(:,:,:,(Qhalf+1):end) = [];
        end
    end

    %% create Cholesky factor L from input X
    % L = tril(X,0) + 1i*triu(X,1).'
    % truncate 
    L       = tril(ones(n_modes), 0) .* X;
    Xupper  = triu(ones(n_modes), 1) .* X;
    L       = L + 1i*permute(Xupper, [2 1 3 4]);
    clear Xupper;

    %% evaluate residual
    % for each mode, evaluate
    %   G = C*L*L'*C' - Y
    G               = pagemtimes(C, L);
    G               = pagemtimes(G, 'none', G, 'ctranspose');
    if issym
        G           = G - Y(:,:,:,1:Qhalf);
    else
        G           = G - Y;
    end
    % inverse transform to get residual in physical space
    F               = ifft(ifft(G, P, 3), Q, 4, symflag);% order is important here due to padding
    clear G;
    % evaluate weighted sum
    resnorm         = sum(abs(F).^2.*rho, 'all');

    %% evaluate gradient of residual with respect to X
    if nargout < 2
        return;
    end

    %% evaluate gradient
    % find weighted residual
    F           = rho .* F / (P*Q);% factor of P*Q for ifft weighting
    % Fourier transform back
    Z           = fft(fft(F, P, 3), Q, 4);% order is important here
    clear F;
    % allocate memory for gradient
    CZC         = pagemtimes(C, 'ctranspose', Z(:,:,:,1:size(C,4)), 'none');
    clear Z;
    CZC         = pagemtimes(CZC, C);
    CZC         = 2*(CZC + pagectranspose(CZC));
    grad        = pagemtimes(CZC, L);
    lowertri    = tril(ones(n_modes), 0);
    lowertri1   = tril(ones(n_modes), -1);
    grad        = lowertri.*real(grad) + pagetranspose(lowertri1.*imag(grad));
    grad        = grad(:);
end