function [resnorm, dGdX] = psdresidual(X, Y, sigma)
    % [res, grad] = psdresidual(X, Y, sigma)
    % evaluate the squared residual in the Frobenius norm sense of
    %
    %   res = |S*J*S - Y|^2
    %
    % where 
    %   Y is a hermitian matrix to evaluate the distance from
    %   J is a positive semi-definite matrix from the Cholesky factorisation
    %       J = L*L'
    % where L is the Cholesky factor 
    %       L = tril(X,0) + 1i*triu(X,1)
    % and S is a diagonal matrix formed from
    %       S = diag(sigma)
    %
    % optionally, evaluate the gradient of the residual
    %   grad = d/dx_i res
    arguments
        X       (:,1)    % optimisation variable
        Y       (:,:)    % (complex) data to fit to objective
        sigma   (:,1)    % weighting
    end
    N       = size(Y,1);
    assert(size(Y,2) == N, 'expected Y to be a square matrix');
    assert(length(sigma) == N, 'expected sigma to be a 1 x size(Y,1) vector')
    assert(size(X,1) == N^2, 'expected there to be numel(Y) optimisation variables');
    X       = reshape(X, [N N]);
    %Y       = 1/2*(Y+Y'); % ensure Y is hermitian

    %% evaluate residual
    L       = tril(X,0) + 1i * triu(X,1).';
    SS      = sigma * sigma.';
    SJS     = (L * L') .* SS; % Hadamard product accelerates S*L*L'*S
    residual= SJS - Y;
    resnorm = norm(residual, 'fro')^2;

    %% optionally evaluate gradient of residual with respect to X
    if nargout < 2
        return;
    end

    % evaluate gradient of residual dG/dX
    W           = residual .* SS; % Hadamard product accelerates W = S * (S*J*S - Y) * S
    dGdX        = 2*(W'+W)*L;
    dGdX        = tril(real(dGdX), 0) + tril(imag(dGdX), -1).';
    dGdX        = dGdX(:);
end