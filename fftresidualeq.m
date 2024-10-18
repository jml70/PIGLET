function [cost, grad] = fftresidualeq(xlambda, Y, C, rho, W, v, Lambda_pos, Lambda_neg)
    % [cost, grad] = fftresidualeq(Xlambda, Y, C)
    %
    % evaluate the cost function 
    %       g(X,lambda) = g_epsilon(X) + g_lambda(X,lambda)
    %       lambda = xlambda(1:n_lambda)
    %            X = reshape(X, [n_modes n_modes M])
    % whose minimum over (X,lambda) minimises the weighted sum-of-squares residual
    %                      N
    %  g_epsilon(X) res = sum ||F_i||^2 * rho_i
    %                     i=1
    % subject to the Lagrange multiplier constraint upon the variance
    %       diag(R_0) = v
    %
    % where 
    %       F_i     is the residual between the model and observations
    %       rho_i   are a set of weights for the residual
    %       C_i     are a set of weighting matrices relating model inputs to outputs
    %       W_i     are a set of weighting matrices that define the variance
    %       v       is the variance
    %       
    % the model X is defined in terms of matrices
    %   G_i = C_i * J_i * C_i' - Y_i        is the residual of the model in Fourier space
    %   J_i = L_i*L_i'                      is a positive definite matrix 
    %   L_i = tril(X_i) + 1i*triu(X_i).'    is the cholesky factor of J
    %
    % to obtain the residual in physical space, we take the inverse
    % transform
    %              1    N
    %   F_i     =----  sum (G_i+conj(G_i)) exp(+2pi*i/(2*N+1))
    %            2*N+1 i=0
    %
    % the covariance at x=0 is defined
    %                             N
    %   R_0     = W_0*J_0*W_0' + sum 2*Real[ W_n*J_n*W_n' ]
    %                            i=1
    % the diagonal elements of R_0 form the variance
    %
    arguments
        xlambda     (:,1)   
        Y           (:,:,:) 
        C           (:,:,:) 
        rho         (:,1)   
        W           (:,:,:)
        v           (:,1)
        Lambda_pos  (:,:)   = []
        Lambda_neg  (:,:)   = []
    end
    n_lambda    = length(v); % number of Lagrange multiplier constraints
    N           = size(rho,1);  % number of total Fourier modes
    assert(mod(N,2)==1, 'expected number of Fourier modes to be odd');
    M           = (N+1)/2;      % number of independent Fourier modes
    n_basis     = size(C, 1);   % number of observables
    n_modes     = size(C, 2);   % number of independent modes 
    assert(size(Y,3) == M, 'expected size(Y,3) to match number of independent Fourier modes');
    assert(size(C,3) == M, 'expected size(C,3) to match number of independent Fourier modes');
    assert(size(Y,1) == n_basis && size(Y,2) == n_basis, 'expected size(Y,[1 2]) to match size(C, 1)');
    assert(size(W,3) == M, 'expected size(W,3) to match number of independent Fourier modes');

    %% extract Lagrange multiplier from optimisation variable
    numx        = n_modes^2*M + n_lambda;
    assert(length(xlambda)==numx, 'expected numel(X)=n_modes^2*N+length(v)')
    lambda      = xlambda(1:n_lambda);
    X           = xlambda((n_lambda+1):end);
    X           = reshape(X, [n_modes n_modes M]);
    %X(:,:,1)    = tril(X(:,:,1));% ensure real X_0

    %% evaluate sum of squares residual and its gradient
    [g_epsilon, grad_epsilon] = fftresidual(X(:), Y, C, rho, Lambda_pos, Lambda_neg);

    %% evaluate gradient of Lagrange multiplier with respect to X
    grad_X      = zeros([n_modes n_modes M]);
    Lambda      = diag(lambda);
    weight      = 2 / N * ones(M,1);
    weight(1)   = weight(1)/2;% half weighting for zeroth mode which is not duplicated
    for m = 1 : M
        A       = W(:,:,m)' * Lambda * W(:,:,m);
        XL      = tril(X(:,:,m), 0);
        XU      = triu(X(:,:,m), 1);
        L       = XL + 1i*XU.';
        dGdX    = (A'+A)*L * weight(m);
        grad_X(:,:,m) = tril(real(dGdX), 0) + tril(imag(dGdX), -1).';
        %grad_X(:,:,m) = weight(m)*real(tril((A+A.')*XL + 1i*(A-A.')*XU.', 0) ...
        %                         + triu(XU*(A+A.') + 1i*XL.'*(A-A.'), 1));
    end

    %% evaluate gradient of Lagrange multiplier with respect to Lambda
    r0          = zeros(n_lambda, 1);
    for m = 1 : M
        L       = tril(X(:,:,m),0) + 1i*triu(X(:,:,m),1).';
        WL      = W(:,:,m)*L;
        r0      = r0 + sum(abs(WL).^2, 2)*weight(m); %diag(WL*WL')*weight(m);% 
    end
    grad_lambda = r0 - v;
    g_lambda    = dot(grad_lambda, lambda, 1);

    %% compose gradient
    rescale     = 3;%length(v)/numel(Y);
    cost        = rescale*g_epsilon - g_lambda;
    grad        = [grad_lambda; rescale*grad_epsilon(:) - grad_X(:)];

