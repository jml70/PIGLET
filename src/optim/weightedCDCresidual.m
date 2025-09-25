function [resnorm, gradX] = weightedCDCresidual(flatx, Y, C, rho, symflag)
    % [resnorm, grad] = weightedCDCresidual(X, Y, C, rho)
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
    %   J_i = diag(X_i) is a positive definite matrix
    %   Y_i is the objective in Fourier space
    %   C_i is a weighting matrix
    arguments
        flatx       (:,1)   
        Y           (:,:,:,:)
        C           (:,:,:,:)
        rho         (:,:,:,:) {mustBeNonnegative}
        symflag     (1,:) {mustBeMember(symflag,{'symmetric','nonsymmetric'})} = 'nonsymmetric'
    end
    tic;
    % flag to handle symmetric (real-valued) inverse transform
    issym       = strcmpi(symflag, 'symmetric');
    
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
    X       = reshape(flatx, n_modes, P, Q);

    %% project data in case of symmetric input
    if issym
        [~,pqpairs]         = idftmtx2(ones(P,Q));
        % apply complex conjugate symmetry 
        %Y(:,:,pqpairs(:,2)) = conj(Y(:,:,pqpairs(:,1)));
        %C(:,:,pqpairs(:,2)) = conj(C(:,:,pqpairs(:,1)));
        % apply symmetry to X variable
        X(:,pqpairs(:,1))   = 1/2*(X(:,pqpairs(:,1)) + X(:,pqpairs(:,2)));
        X(:,pqpairs(:,2))   = X(:,pqpairs(:,1));
    end

    %% evaluate residual
    % for each mode, evaluate
    %   G = C*diag(X)^2*C' - Y
    G               = -Y;
    for q = 1 : Q
        G(:,:,:,q)  = G(:,:,:,q) + pagemtimes(C(:,:,:,q) .* shiftdim(X(:,:,q),-1), 'none', C(:,:,:,q), 'ctranspose');
    end
    % inverse transform to get residual in physical space
    F               = ifft(ifft(G, P, 3), Q, 4, symflag);% order is important here due to padding
    clear G;
    % evaluate weighted sum
    resnorm         = sum(abs(F).^2.*rho, 'all');

    %% evaluate gradient of residual with respect to X
    if nargout < 2
        %return;
    end

    %% evaluate gradient
    % find weighted residual
    F           = rho .* F / (P*Q);% factor of P*Q for ifft weighting
    % Fourier transform back
    Z           = fft(fft(F, P, 3), Q, 4);% order is important here
    clear F;
    gradX       = zeros(n_modes, P, Q);
    for q = 1 : Q
        ZC      = pagemtimes(Z(:,:,:,q), C(:,:,:,q));
        %ZCr     = real(ZC);
        %ZCi     = imag(ZC);
        %Cr      = real(C(:,:,:,q));
        %Ci      = imag(C(:,:,:,q));
        %gradX(:,:,q)= 2*reshape(dot(Cr, ZCr, 1) + dot(Ci, ZCi, 1), [n_modes P]);
        gradX(:,:,q) = reshape(2*real(dot(C(:,:,:,q), ZC, 1)), [n_modes P]);
    end
    % allocate memory for gradient
    %CZC         = pagemtimes(C, 'ctranspose', Z(:,:,:,1:size(C,4)), 'none');
    %clear Z;
    %CZC         = pagemtimes(CZC, C);
    %grad        = (CZC + pagectranspose(CZC));
    %gradX       = zeros(size(X));
    %for m = 1 : n_modes
    %    gradX(m,:)= real(grad(m,m,:));
    %end

    %% apply symmetry
    if issym
        gradX(:,pqpairs(:,1)) = 1/2 *( gradX(:,pqpairs(:,1)) + gradX(:,pqpairs(:,2)) );
        gradX(:,pqpairs(:,2)) = gradX(:,pqpairs(:,1)); 
    end

    %% flatten output
    gradX       = gradX(:);
    toc;
end