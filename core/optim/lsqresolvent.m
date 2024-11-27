function [J, Yhat] = lsqresolvent(Y, C, rho, posdef, pgtol)
    % J = lsqrdft2(Y, C, rho)
    %
    % minimise the sum of squares residual based on the Frobenius norm of
    %          P   Q
    %   res = sum sum ||F_ij||^2 * rho_ij
    %         i=1 j=1
    % where the matrices F_ij are defined by
    %   F   = ifft(ifft(G, P, 3), Q, 4, 'symmetric') 
    % with
    %   G(:,:,i,j) = C(:,:,i,j)*C(:,:,i,j)' - Y(:,:,i,j)
    %
    % for the optimisation variable J_{ij}, which is a set of diagonal
    % matrices
    %
    % if posdef flag is set, then the optimisation enforces the condition
    % that J_ij is positive definite
    %
    % the matrices F_i are real-valued. 
    %
    % Inputs:
    %   Y       (n_basis,n_modes,P,Q)   objective in Fourier space
    %   C       (n_basis,n_modes,P,Q)   constraint matrix, representing the column space of Z_i
    %   rho     (P,Q)                   weight for residual in physical space
    %   posdef  logical                 flag indicating whether to use positive definite constraint
    %   pgtol   (1,1)                   tolerance on objective gradient for convergence, default = 1e-5
    arguments
        Y       (:,:,:,:) 
        C       (:,:,:,:) 
        rho     (:,:,:,:)   
        posdef  (1,1) {mustBeInteger}       = 0
        pgtol   (1,1) = 1e-5 % tolerance on gradient for convergence
    end
    P       = size(rho,3);  % number of total Fourier modes
    Q       = size(rho,4);  % 
    Qhalf   = (Q+1)/2;      % truncated size for real modes
    assert(mod(P,2)==1, 'expected number of Fourier modes to be odd');
    assert(mod(Q,2)==1, 'expected number of Fourier modes to be odd');

    n_basis = size(C, 1);   % number of observables
    n_modes = size(C, 2);   % number of independent modes 
    n_indep = (P*Q+1)/2;
    assert(size(Y,1) == n_basis && size(Y,2) == n_basis, 'expected size(Y,[1 2]) to match size(C, 1)');
    assert(size(Y,3) == P, 'expected size(Y,3) to match size(rho,3)');
    assert(size(C,3) == P, 'expected size(C,3) to match size(rho,3)');
    assert(size(C,4) == Q, 'expected size(Y,4) to match size(rho,4)');
    assert(size(Y,4) == Q, 'expected size(Y,4) to match size(rho,4)');

    %% impose conditions on Y
    % the matrices Y_ij must be Hermitian
    Y       = 1/2*(Y + pagectranspose(Y));

    %% pre-solve unweighted minimisation problem
    % solve C * diag(J) * C' = Y in least squares sense for non-negative J
    J0          = zeros(n_modes, P, Q);
    [~,pqpairs] = idftmtx2(ones(P,Q));
    for idx = 1 : size(pqpairs,1)
        tic;
        pq      = pqpairs(idx,1);
        J0(:,pq)= lsqCDCnonneg(C(:,:,pq), Y(:,:,pq));
        qp      = pqpairs(idx,2);
        J0(:,qp)= J0(:,pq);
        toc;
    end

    %% solve minimisation problem with Lagrange multiplier constraint
    % lower bound: entries of X must be positive
    lb              = zeros(n_modes, P, Q);
    % there is no upper bound
    ub              = +inf(n_modes, P, Q);
    % define options
    opts            = struct();
    opts.x0         = J0(:);% initial condition
    opts.maxIts     = posdef;% maximum number of iterations 
    opts.pgtol      = pgtol;% tolerance for convergence
    opts.factr      = 1e1;  % see lbfgsb source code. "1e1 for high accuracy"
    opts.m          = 10;% Number of limited-memory vectors to use in the algorithm
    objective       = @(X) weightedCDCresidual(X(:), Y, C, rho, 'symmetric');
    % invoke solver
    [J,res1,info]   = lbfgsb(objective, lb(:), ub(:), opts);
    fprintf('final residual:  %10.3g\n', res1);
    disp(info);

    %% evaluate solution for J
    % unflatten
    J               = reshape(J, [n_modes P Q]);
    J(:,pqpairs(:,1))=1/2*(J(:,pqpairs(:,1)) + J(:,pqpairs(:,2)));
    J(:,pqpairs(:,2))=J(:,pqpairs(:,1));% enforce complex conjugate symmetry
    
    %% evaluate solution for Y if requested
    if nargout < 2
        return;
    end
    Yhat            = pagemtimes(C .* shiftdim(J, -1), 'none', C, 'ctranspose');
end
    