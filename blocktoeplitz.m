function T = blocktoeplitz(t, order)
    n_unique = size(t,2);
    if nargin < 2
        order= toeplitz(1 : n_unique);
    end
    T_i      = cell(1, n_unique);
    for b = 1 : n_unique
        T_i{b}=toeplitz(t(:,b));
    end
    T       = cell2mat(T_i(order));
end