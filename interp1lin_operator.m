function [C, i, a] = interp1lin_operator(x1, xi)
    % C = interp1lin_operator(x1, xi)
    % define a sparse linear operator C such that
    %   y = C * f(:)
    %     = interp1(x1, f, xi, 'linear', 'extrap')
    % i.e. C represents the interpolation kernel of the data f(x1) at xi
    %
    % Input:
    %   x1  coordinate axis along first dimension of f
    %   xi  locations to interpolate
    % Output:
    %   C   n_i x n_f array representing the bilinear interpolation operator
    %       where n_i = size(xi,1) and n_f = numel(f)

    arguments
        x1  (1,:)   double
        xi  (1,:)   double
    end
    % define size of data
    n_x1    = length(x1);
    n_i     = size(xi, 2);

    %% build the operator C
    iC      = [];
    jC      = [];
    vC      = [];
    for col = 1 : n_x1
        delta           = zeros(1, n_x1);
        delta(col)      = 1;
        coeff           = interp1(x1, delta, xi(1,:).', 'linear', 'extrap');
        [row,~,nzcoeff] = find(coeff);
        iC              = [iC; row];
        jC              = [jC; col*ones(length(row),1)];
        vC              = [vC; nzcoeff];
    end
    C       = sparse(iC, jC, vC, n_i, n_x1);

    %% optionally return index and coefficients
    if nargout < 2
        return;
    end
    [iC,order]  = sort(iC, 'ascend');
    jC          = jC(order,1);
    vC          = vC(order,1);
    % return coefficients and indices
    i           = [jC(1:2:end,1), jC(2:2:end,1)];
    a           = [vC(1:2:end,1), vC(2:2:end,1)];
end